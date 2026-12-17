"""Timed dense inference and separate audit of every test decision."""

import csv
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns
from contextlib import ExitStack

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from xgboost._data_utils import array_interface

from bounds import build, export, partition

METHODS = ["native", "full", "symmetric", "signed", "grid", "half"]
SEEDS = [17, 41]
TABLES = METHODS[2:5]
P = ct.c_void_p


class Model(ct.Structure):
    _fields_ = [
        (k, P) for k in "nodes roots features cuts table booster predict".split()
    ] + [(k, ct.c_int) for k in ("trees", "width", "stride")]


lib = ct.CDLL(str(Path("kernel.so").resolve()))
lib.score.argtypes = [ct.POINTER(Model), P, ct.c_int, ct.c_char_p, P, P, P]
lib.score.restype = ct.c_longlong
if not lib.ieee_mode():
    raise RuntimeError("Requires IEEE round-to-nearest with subnormals")


class Predictor:
    def __init__(self, booster, train):
        self.booster = booster
        trees, self.nodes, self.roots = export(booster)
        self.features, self.cuts = partition(trees, train)
        self.tables, self.setup = {}, []
        for method in TABLES:
            start = perf_counter_ns()
            table = build(trees, self.features, self.cuts, method)
            elapsed = perf_counter_ns() - start
            self.tables[method] = table
            self.setup.append([method, elapsed, table.nbytes, *self.features])

    def arm(self, method, stride=0):
        n = len(self.roots)
        if method in TABLES and (stride <= 0 or n % stride):
            raise ValueError("Check interval must divide tree count")
        return Model(
            self.nodes.ctypes.data,
            self.roots.ctypes.data,
            self.features.ctypes.data,
            self.cuts.ctypes.data if method == "grid" else None,
            self.tables[method].ctypes.data if method in TABLES else None,
            self.booster.handle,
            ct.cast(xgb.core._LIB.XGBoosterPredictFromDense, P),
            n // 2 if method == "half" else n,
            self.booster.num_features(),
            -1 if method == "native" else stride,
        )


def request(x, audit=False):
    assert x.flags.c_contiguous and x.dtype == np.float32 and x.ndim == 2
    n = len(x)
    labels = np.empty(n, "u1")
    margins, used = np.empty(n, "f"), np.empty(n, "i4")
    args = (
        x.ctypes.data,
        n,
        array_interface(x),
        labels.ctypes.data,
        margins.ctypes.data if audit else None,
        used.ctypes.data if audit else None,
    )

    def run(model):
        # Keep backing arrays alive throughout the call.
        if model.width != x.shape[1]:
            raise ValueError("Wrong feature count")
        ns = lib.score(ct.byref(model), *args)
        if ns < 0:
            raise RuntimeError(xgb.core._LIB.XGBGetLastError())
        return (labels, margins, used) if audit else (ns, labels)

    return run


def load(name, seed):
    positive, digest = {
        "magic": (
            b"g",
            "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a",
        ),
        "htru": (
            b"1",
            "b13b4d8929e96ecd196e464c1c8a454c3ac2ffa631015f6388957531a9923f59",
        ),
    }[name]
    path = Path("data", name + ".csv")
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected dataset")
    rows = [
        line.strip().split(b",")
        for line in path.read_bytes().splitlines()
        if line.strip()
    ]
    x = np.array([r[:-1] for r in rows], "f")
    y = np.array([int(r[-1] == positive) for r in rows])
    assert y.sum() == (12332 if name == "magic" else 1639)
    a, b = train_test_split(
        np.arange(len(y)), test_size=0.4, random_state=seed, stratify=y
    )
    v, t = train_test_split(b, test_size=0.5, random_state=seed, stratify=y[b])
    return x[a], y[a], x[v], x[t], y[t], t


def train_model(x, y, seed, depth):
    params = dict(
        objective="binary:logistic",
        eta=0.08,
        nthread=1,
        seed=seed,
        tree_method="hist",
        max_depth=depth,
        base_score=0.5,
    )
    return xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), 256)


def trials(x, arms, batch, blocks, calls, rng):
    for arm in arms.values():
        request(x[:batch])(arm)
    for block in range(blocks):
        inputs = x[rng.integers(len(x), size=(calls, batch))]
        calls_ready = [request(row) for row in inputs]
        order = list(arms)
        rng.shuffle(order)
        ref = None
        for rank, key in enumerate(order):
            times, labels = zip(*(f(arms[key]) for f in calls_ready))
            if key != "half":
                # Copy because each method writes into the same output buffers.
                if ref is None:
                    ref = np.array(labels)
                else:
                    np.testing.assert_array_equal(ref, labels)
            yield key, block, rank, times


def tune(p, val, batch, rng, record):
    arms = {(m, k): p.arm(m, k) for m in TABLES for k in (4, 16, 64)}
    totals = {a: [] for a in arms}
    for key, block, _, ns in trials(val, arms, batch, 5, 96 if batch == 1 else 4, rng):
        totals[key].append(sum(ns))
        record.append([batch, *key, block, sum(ns)])
    return {m: min((4, 16, 64), key=lambda k: np.median(totals[m, k])) for m in TABLES}


def run(out, stack):
    out.mkdir(exist_ok=True)
    files = {}
    for name, fields in {
        "setup": "method build_ns bytes f0 f1",
        "validation": "batch method stride block total_ns",
        "timing": "batch condition method stride block order call ns",
        "audit": "condition row y margin near full_diff half_flip sym4 sym16 sym64 signed4 signed16 signed64 grid4 grid16 grid64",
        "models": "train test model_sha256",
    }.items():
        f = stack.enter_context((out / (name + ".csv")).open("w", newline=""))
        files[name] = csv.writer(f, lineterminator="\n")
        files[name].writerow(["dataset", "depth", "seed", *fields.split()])
    for dataset in ("magic", "htru"):
        for depth in (3, 6):
            for seed in SEEDS:
                case = [dataset, depth, seed]
                print(case, flush=True)
                tr, ty, v, test, y, index = load(dataset, seed)
                model = train_model(tr, ty, seed, depth)
                files["models"].writerow(
                    case
                    + [
                        len(tr),
                        len(test),
                        sha256(model.save_raw(raw_format="json")).hexdigest(),
                    ]
                )
                p = Predictor(model, tr)
                for row in p.setup:
                    files["setup"].writerow(case + row)
                rng = np.random.default_rng(seed + depth * 100)
                records = []
                choices = {b: tune(p, v, b, rng, records) for b in (1, 256)}
                for row in records:
                    files["validation"].writerow(case + row)
                masked = test.copy()
                masked[np.random.default_rng(seed).random(test.shape) < 0.2] = np.nan
                for condition, x in [("clean", test), ("missing", masked)]:
                    ref = model.inplace_predict(x, predict_type="margin")
                    near = np.zeros(len(x), "i4")
                    near[np.argsort(abs(ref))[: len(x) // 10]] = 1
                    columns = []
                    for m in METHODS:
                        for k in (4, 16, 64) if m in TABLES else (0,):
                            label, margin, used = request(x, True)(p.arm(m, k))
                            if m == "half":
                                half = (label != (ref > 0)).astype(int)
                                continue
                            np.testing.assert_array_equal(label, ref > 0)
                            if m in TABLES:
                                columns.append(used)
                            else:
                                np.testing.assert_array_equal(margin, ref)
                                diff = abs(margin - ref)
                    for row in zip(index, y, ref, near, diff, half, *columns):
                        files["audit"].writerow(case + [condition, *row])
                    for b, selected in choices.items():
                        arms = {m: p.arm(m, selected.get(m, 0)) for m in METHODS}
                        for m, block, rank, times in trials(
                            x, arms, b, 9, 256 if b == 1 else 12, rng
                        ):
                            prefix = case + [
                                b,
                                condition,
                                m,
                                selected.get(m, 0),
                                block,
                                rank,
                            ]
                            files["timing"].writerows(
                                prefix + [i, t] for i, t in enumerate(times)
                            )


if __name__ == "__main__":
    with ExitStack() as stack:
        run(Path(sys.argv[1]), stack)
