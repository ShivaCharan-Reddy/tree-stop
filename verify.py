"""Audit the recorded exits using native leaf IDs and vectorized prefix sums."""

import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from experiment import load, train_model


def leaf_ranges(trees, train, x):
    """Construct extrema without inverse arithmetic or the compiled evaluator."""
    roots = [
        tree["split_indices"][0] for tree in trees if tree["left_children"][0] != -1
    ]
    cols = sorted(range(x.shape[1]), key=lambda j: -roots.count(j))[:2]
    bins = [np.percentile(train[:, j], [25, 50, 75]).astype("f") for j in cols]
    keys = (
        1
        + 4 * np.searchsorted(bins[0], x[:, cols[0]], side="right")
        + np.searchsorted(bins[1], x[:, cols[1]], side="right")
    )
    keys[np.isnan(x[:, cols]).any(axis=1)] = 0
    grid = np.empty((17, len(trees), 2), "f")
    for t, tree in enumerate(trees):
        groups = [[] for _ in range(17)]
        stack = [(0, list(range(17)))]
        while stack:
            node, cells = stack.pop()
            left, right = tree["left_children"][node], tree["right_children"][node]
            f, cut = (
                tree["split_indices"][node],
                np.float32(tree["split_conditions"][node]),
            )
            if left < 0:
                for cell in cells:
                    groups[cell].append(cut)
            elif f not in cols:
                stack.extend([(left, cells), (right, cells)])
            else:
                axis = cols.index(f)
                a, b = [0], [0]
                for cell in cells:
                    if cell == 0:
                        continue
                    idx = divmod(cell - 1, 4)[axis]
                    if idx == 0 or bins[axis][idx - 1] < cut:
                        a.append(cell)
                    if idx == 3 or bins[axis][idx] > cut:
                        b.append(cell)
                stack.extend([(left, a), (right, b)])
        grid[:, t] = [(min(v), max(v)) for v in groups]
    signed = grid[:1]
    caps = np.abs(signed).max(axis=2)
    yield "sym", np.stack([-caps, caps], axis=2), np.zeros_like(keys)
    yield "signed", signed, np.zeros_like(keys)
    yield "grid", grid, keys


def forward(scores, tables, keys, stops):
    """Complete both extreme suffixes in the original float32 order."""
    values = scores[np.arange(len(stops)), stops - 1]
    lo, hi = values.copy(), values.copy()
    for t in range(stops.min(), 256):
        mask = stops <= t
        lo[mask] += tables[keys[mask], t, 0]
        hi[mask] += tables[keys[mask], t, 1]
    return lo, hi


def check(path):
    data = pd.read_csv(path / "audit.csv", float_precision="round_trip")
    models = pd.read_csv(path / "models.csv")
    evidence = []
    for m in models.itertuples():
        tr, y, _, clean, truth, ids = load(m.dataset, m.seed)
        model = train_model(tr, y, m.seed, m.depth)
        raw = model.save_raw(raw_format="json")
        assert sha256(raw).hexdigest() == m.model_sha256
        trees = json.loads(raw)["learner"]["gradient_booster"]["model"]["trees"]
        weights = [np.array(t["split_conditions"], "f") for t in trees]
        for cond in ("clean", "missing"):
            x = clean.copy()
            if cond == "missing":
                x[np.random.default_rng(m.seed).random(x.shape) < 0.2] = np.nan
            d = data[
                (data.dataset == m.dataset)
                & (data.depth == m.depth)
                & (data.seed == m.seed)
                & (data.condition == cond)
            ]
            np.testing.assert_array_equal(ids, d.row)
            np.testing.assert_array_equal(truth, d.y)
            leaves = model.predict(xgb.DMatrix(x, nthread=1), pred_leaf=True).astype(
                int
            )
            scores = np.column_stack(
                [w[i] for w, i in zip(weights, leaves.T, strict=True)]
            )
            np.cumsum(scores, axis=1, out=scores)
            np.testing.assert_array_equal(scores[:, -1], d.margin.to_numpy("f"))
            expected = scores[:, -1] > 0
            np.testing.assert_array_equal((scores[:, 127] > 0) != expected, d.half_flip)
            for method, table, keys in leaf_ranges(trees, tr, x):
                stops = d[method + "4"].to_numpy()
                assert ((stops >= 4) & (stops <= 256)).all()
                lo, hi = forward(scores, table, keys, stops)
                np.testing.assert_array_equal(lo > 0, expected)
                np.testing.assert_array_equal(hi > 0, expected)
                lo, hi = forward(scores, table, keys, np.maximum(4, stops - 4))
                assert ((stops == 4) | ((lo <= 0) & (hi > 0))).all()
                for k in (16, 64):
                    np.testing.assert_array_equal(
                        ((stops + k - 1) // k) * k, d[method + str(k)]
                    )
            # A prefix could in general be negative when certified positive.
            # Here each remaining tree's extrema can be one-sided. Measure
            # prefix flips separately and verify using the undiscarded suffix.
            for c in d.columns[10:]:
                stride = int("".join(i for i in c if i.isdigit()))
                exits = d[c].to_numpy()
                assert ((exits > 0) & (exits <= 256) & (exits % stride == 0)).all()
                prefix = scores[np.arange(len(x)), exits - 1]
                diff = int(((prefix > 0) != expected).sum())
                evidence.append([m.dataset, m.depth, m.seed, cond, c, len(x), diff])
    pd.DataFrame(
        evidence,
        columns=[
            "dataset",
            "depth",
            "seed",
            "condition",
            "method",
            "n",
            "prefix_sign_changes",
        ],
    ).to_csv(path / "prefix.csv", index=False)
    print("Native leaf audit passed for", len(data), "row-model conditions")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
