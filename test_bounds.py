import itertools
import unittest

import numpy as np

from bounds import possible, thresholds
from experiment import Predictor, load, request, train_model


class BoundTests(unittest.TestCase):
    def test_ties_and_subnormals(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        tab = thresholds(np.array([[[0, 0]]], dtype="f"))
        self.assertEqual(tab[0, 0, 0], tiny)
        self.assertEqual(tab[0, 0, 1], 0)

    def test_cancellation(self):
        # Real-arithmetic lookahead would certify the wrong sign here.
        s = np.float32(2**24)
        self.assertEqual(2**24 + 1 - 2**24, 1)
        self.assertEqual(s + np.float32(1) - s, 0)
        pos, neg = thresholds(np.array([[[1, 1], [-s, -s]]], "f"))[0, 0]
        self.assertGreater(pos, s)
        self.assertGreaterEqual(neg, s)

    def test_enumerate_suffixes(self):
        rng = np.random.default_rng(39)
        e = np.sort(rng.normal(size=(11, 5, 2)).astype("f"), axis=-1)
        for ranges, table in zip(e, thresholds(e)):
            for i, (positive, negative) in enumerate(table):
                # Check both sides and the immediate outside floats independently.
                states = np.array(
                    [
                        positive,
                        negative,
                        np.nextafter(positive, np.float32(-np.inf)),
                        np.nextafter(negative, np.float32(np.inf)),
                    ],
                    "f",
                )
                finals = []
                for suffix in itertools.product(*ranges[i:]):
                    v = states.copy()
                    for leaf in suffix:
                        v += leaf
                    finals.append(v)
                finals = np.array(finals)
                self.assertTrue(np.all(finals[:, 0] > 0))
                self.assertTrue(np.all(finals[:, 1] <= 0))
                self.assertTrue(np.any(finals[:, 2] <= 0))
                self.assertTrue(np.any(finals[:, 3] > 0))

    def test_half_open_repeated_split(self):
        tree = dict(
            left_children=[1, 3, -1, -1, -1],
            right_children=[2, 4, -1, -1, -1],
            split_conditions=[2, 1, 8, 9, 10],
            split_indices=[0] * 5,
        )
        self.assertEqual(list(possible(tree, {0: (1, 2)})), [10])
        self.assertEqual(list(possible(tree, {0: (2, 3)})), [8])
        self.assertEqual(sorted(possible(tree, {})), [8, 9, 10])

    def test_end_to_end_boundaries(self):
        tr, y, _, x, *_ = load("htru", 17)
        booster = train_model(tr, y, 17, 3)
        p = Predictor(booster, tr)
        with self.assertRaises(ValueError):
            p.arm("grid", 7)
        a = x[:300].copy()
        a[0] = np.nan
        for i, f in enumerate(p.features):
            a[1:, f] = np.resize(p.cuts[i], 299)
        for j, node in enumerate(p.nodes[p.nodes["f0"] >= 0][:200]):
            a[j + 1, node["f2"]] = node["f3"]
        ref = booster.inplace_predict(a, predict_type="margin")
        for m in ["full", "native", "signed", "grid", "symmetric"]:
            arm = p.arm(m, 0 if m in ["full", "native"] else 4)
            self.assertTrue((request(a)(arm)[1] == (ref > 0)).all())
            self.assertTrue((request(a, True)(arm)[0] == (ref > 0)).all())
