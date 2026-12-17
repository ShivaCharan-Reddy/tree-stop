"""Check the public summaries against the raw measurements without ML dependencies."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def read(folder, name):
    with (Path(folder) / (name + ".csv")).open() as stream:
        yield from csv.DictReader(stream)


def key(row):
    return tuple(row[k] for k in ("dataset", "depth", "seed", "condition", "batch"))


def check():
    rows = list(read("results", "audit"))
    assert len(rows) == 59072 and all(float(r["full_diff"]) == 0 for r in rows)
    for condition, flips, errors in [("clean", 318, 2125), ("missing", 855, 8848)]:
        view = [r for r in rows if r["condition"] == condition]
        assert len(view) == 29536 and sum(int(r["half_flip"]) for r in view) == flips
        assert sum((float(r["margin"]) > 0) != int(r["y"]) for r in view) == errors
        print(
            condition,
            len(view),
            "cases,",
            flips,
            "half-model changes,",
            errors,
            "reference errors",
        )
    for dataset in ("htru", "magic"):
        used = [
            int(r["grid4"])
            for r in rows
            if r["dataset"] == dataset and r["condition"] == "clean"
        ]
        print(
            dataset,
            round(100 * (1 - sum(used) / len(used) / 256), 1),
            "% of trees skipped",
        )
    for folder in ("results", "repeat"):
        totals = defaultdict(int)
        for r in read(folder, "timing"):
            totals[key(r), r["method"]] += int(r["ns"])
        ratios = defaultdict(list)
        for r in read(folder, "ratios"):
            k = key(r)
            rate = totals[k, r["base"]] / totals[k, "grid"]
            assert abs(rate - float(r["ratio"])) < 1e-6
            if r["condition"] == "clean":
                ratios[r["batch"], r["base"]].append(rate)
        for b in ("1", "256"):
            scores = ratios[b, "native"]
            assert len(scores) == 8 and all((s > 1) == (b == "1") for s in scores)
            print(
                folder,
                b,
                "row(s), median vs native",
                round(median(scores), 3),
                "vs full",
                round(median(ratios[b, "full"]), 3),
            )


if __name__ == "__main__":
    check()
