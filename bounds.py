"""Build safe decision thresholds for a fixed-order, scalar float32 ensemble."""

import json
from itertools import product

import numpy as np


def floats(keys):
    """Decode increasing integer ranks, with -0 immediately before +0."""
    bits = np.where(keys >= 2**31, keys ^ 2**31, 2**32 - 1 - keys)
    return bits.astype(np.uint32).view(np.float32)


def inverse_add(delta, target, positive):
    # Search [-inf, +inf], excluding all NaNs. Find the first rank with
    # s + delta >= target, or the last with s + delta <= target.
    low = np.full(delta.shape, 0x007FFFFF, dtype=np.int64)
    high = np.full(delta.shape, 0xFF800000, dtype=np.int64)
    for _ in range(32):
        mid = (low + high + int(not positive)) // 2
        value = floats(mid) + delta
        right = (value < target) if positive else (value <= target)
        low = np.where(right, mid + int(positive), low)
        high = np.where(right, high, mid - int(not positive))
    assert np.array_equal(low, high)
    return floats(low)


def thresholds(extrema):
    """Input shape (regions, trees, 2). Columns are minimum, maximum."""
    regions, trees, _ = extrema.shape
    table = np.empty((regions, trees + 1, 2), dtype="f")
    table[:, trees] = [np.nextafter(np.float32(0), np.float32(1)), 0]
    for t in reversed(range(trees)):
        for side in (0, 1):
            table[:, t, side] = inverse_add(
                extrema[:, t, side], table[:, t + 1, side], side == 0
            )
    return table


def possible(tree, ranges, node=0):
    """Overapproximate leaves reachable within half-open feature intervals."""
    left = tree["left_children"][node]
    cut = np.float32(tree["split_conditions"][node])
    if left == -1:
        yield cut
        return
    feature = tree["split_indices"][node]
    lo, hi = ranges.get(feature, (-np.inf, np.inf))
    if lo < cut:
        yield from possible(tree, ranges, left)
    if hi > cut:
        yield from possible(tree, ranges, tree["right_children"][node])


def export(model):
    doc = json.loads(model.save_raw(raw_format="json"))["learner"]
    param = doc["learner_model_param"]
    gb = doc["gradient_booster"]
    if (
        gb["name"] != "gbtree"
        or doc["objective"]["name"] != "binary:logistic"
        or param["base_score"] != "[5E-1]"
        or param["num_target"] != "1"
    ):
        raise ValueError("Requires the study binary model with zero initial margin")
    trees = gb["model"]["trees"]
    rows, roots = [], []
    for tree in trees:
        if any(tree["split_type"]):
            raise ValueError("Categorical trees unsupported")
        base = len(rows)
        roots.append(base)
        for lft, rgt, f, v, default in zip(
            *(
                tree[k]
                for k in (
                    "left_children",
                    "right_children",
                    "split_indices",
                    "split_conditions",
                    "default_left",
                )
            ),
            strict=True,
        ):
            rows.append((base + lft if lft >= 0 else -1, base + rgt, f, v, default))
    nodes = np.array(rows, dtype="i4,i4,i4,f4,i4")
    assert np.isfinite(nodes["f3"]).all()
    return trees, nodes, np.array(roots, dtype="i4")


def partition(trees, train):
    roots = [t["split_indices"][0] for t in trees if t["left_children"][0] >= 0]
    counts = np.bincount(roots, minlength=train.shape[1])
    features = np.argsort(-counts, kind="stable")[:2].astype("i4")
    cuts = (
        np.quantile(train[:, features], [0.25, 0.5, 0.75], axis=0).T.copy().astype("f")
    )
    return features, cuts


def build(trees, features, cuts, method):
    regions = [{}]  # always include an unconditional fallback for missing keys
    if method == "grid":
        edges = [[-np.inf, *c, np.inf] for c in cuts]
        for pair in product(range(4), repeat=2):
            regions.append(
                {f: (e[i], e[i + 1]) for f, e, i in zip(features, edges, pair)}
            )
    extrema = np.empty((len(regions), len(trees), 2), dtype="f")
    for r, region in enumerate(regions):
        for t, tree in enumerate(trees):
            values = list(possible(tree, region))
            if method == "symmetric":
                cap = max(map(abs, values))
                extrema[r, t] = -cap, cap
            else:
                extrema[r, t] = min(values), max(values)
    return thresholds(extrema)
