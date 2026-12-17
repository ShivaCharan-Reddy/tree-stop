"""Rebuild the decision tables and figure from recorded requests."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEY = ["dataset", "depth", "seed", "condition"]
INDEX = KEY + ["batch"]
BASES = ["native", "full", "symmetric", "signed"]


def compare(timing):
    rng = np.random.default_rng(1009)
    metrics, ratios = [], []
    for case, frame in timing.groupby(INDEX):
        totals = frame.groupby(["block", "method"]).ns.sum().unstack()
        assert totals.shape == (9, 6) and not totals.isna().any().any()
        draws = rng.integers(9, size=(5000, 9))
        p99, rate = {}, {}
        for name, sub in frame.groupby("method"):
            assert len(sub) == 9 * (256 if case[-1] == 1 else 12)
            rate[name] = case[-1] * 1e9 / sub.ns.mean()
            p99[name] = sub.ns.quantile(0.99) / 1000
            metrics.append(
                [
                    *case,
                    name,
                    sub.stride.iloc[0],
                    rate[name],
                    sub.ns.median() / 1000,
                    p99[name],
                ]
            )
        for base in BASES:
            paired = totals[base].values[draws].sum(1) / totals.grid.values[draws].sum(
                1
            )
            lo, hi = np.quantile(paired, [0.025, 0.975])
            tail = p99["grid"] / p99[base]
            ratios.append(
                [
                    *case,
                    base,
                    rate["grid"] - rate[base],
                    rate["grid"] / rate[base],
                    lo,
                    hi,
                    tail,
                    int(lo > 1.05 and tail <= 1.05),
                ]
            )
    return (
        pd.DataFrame(
            metrics, columns=INDEX + ["method", "stride", "rows_s", "p50_us", "p99_us"]
        ),
        pd.DataFrame(
            ratios,
            columns=INDEX
            + ["base", "delta_rows_s", "ratio", "lo", "hi", "p99_ratio", "speed_gate"],
        ),
    )


def audit_stats(audit):
    assert audit.full_diff.max() == 0 and len(audit) == 59072
    for stride in [4, 16, 64]:
        assert (audit[f"grid{stride}"] <= audit[f"signed{stride}"]).all()
        assert (audit[f"signed{stride}"] <= audit[f"sym{stride}"]).all()
    work = []
    for case, frame in audit.groupby(KEY):
        for group, rows in [
            ("all", frame),
            ("near", frame[frame.near == 1]),
            ("y0", frame[frame.y == 0]),
            ("y1", frame[frame.y == 1]),
        ]:
            errors = ((rows.margin > 0) != rows.y).sum()
            work.append(
                [
                    *case,
                    group,
                    len(rows),
                    errors,
                    rows.half_flip.sum(),
                    rows.sym4.mean(),
                    rows.signed4.mean(),
                    rows.grid4.mean(),
                    (rows.grid4 == 256).mean(),
                ]
            )
    return pd.DataFrame(
        work,
        columns=KEY
        + [
            "group",
            "n",
            "errors",
            "flips_half",
            "sym4",
            "signed4",
            "grid4",
            "no_exit_grid4",
        ],
    )


def plot(ratios, path):
    fig, panels = plt.subplots(1, 2, figsize=(10.8, 5.1), sharey=True)
    for ax, b in zip(panels, [1, 256]):
        clean = ratios[(ratios.condition == "clean") & (ratios.batch == b)]
        for base, color, dy in [
            ("native", "#007478", -0.12),
            ("full", "#b34a18", 0.12),
        ]:
            sub = clean[clean.base == base]
            y = np.arange(len(sub)) + dy
            ax.hlines(y, sub.lo, sub.hi, color=color, lw=2)
            ax.scatter(sub.ratio, y, color=color, s=24, label="vs " + base)
        ax.set_yticks(
            range(8),
            [f"{r.dataset.upper()}   d{r.depth}   s{r.seed}" for r in sub.itertuples()],
        )
        ax.axvline(1, color="#273245", ls="--")
        ax.set_xscale("log")
        ticks = [1, 2, 4, 8, 16] if b == 1 else [0.4, 0.6, 1, 1.5, 2]
        ax.set_xticks(ticks, [f"{i:g}×" for i in ticks])
        ax.minorticks_off()
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(f"{b} row" + ("s" if b > 1 else "") + " per request", loc="left")
    panels[0].invert_yaxis()
    fig.suptitle(
        "Grid throughput relative to each full predictor",
        x=0.03,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    panels[1].legend(
        frameon=False, loc="upper left", bbox_to_anchor=(0.3, 1.17), ncol=2
    )
    fig.text(
        0.03,
        0.035,
        "Clean inputs  /  d = depth cap, s = seed  /  95% paired block intervals  /  above 1× favors grid",
    )
    fig.tight_layout(rect=[0.015, 0.07, 1, 0.97])
    fig.savefig(path, dpi=160)


def main(out):
    speed, ratios = compare(pd.read_csv(out / "timing.csv"))
    work = audit_stats(pd.read_csv(out / "audit.csv"))
    for name, df in [("speed", speed), ("ratios", ratios), ("work", work)]:
        df.to_csv(out / (name + ".csv"), index=False, float_format="%.7f")
    plot(ratios, out / "throughput.png")
    print(
        ratios.query("condition=='clean'")
        .groupby(["batch", "base"])
        .ratio.agg(["min", "median", "max"])
    )
    print(
        work.query("group=='all'")
        .groupby("condition")[["n", "errors", "flips_half"]]
        .sum()
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
