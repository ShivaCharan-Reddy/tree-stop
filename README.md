# Tree Stop · When is a binary prediction already decided?

**Keep native XGBoost for batches.** A two-feature lookup table let a CPU discard roughly one in three trees on a pulsar dataset without changing any decisions. At 256 rows per request it still lost to native XGBoost in every clean test case. Saving tree visits and improving serving throughput are different outcomes.

An astronomical screening service may only need to decide which candidates enter a review queue. Dropping half the trees sent 318 of 29,536 clean model–row pairs to a different side of the threshold. A reviewer pays for extra candidates and may never see a dropped one. This study tests an alternative that can stop only once all remaining leaf contributions leave the final class unchanged. It measures prediction on a shared CPU. It makes no claims about training cost, energy or actual survey operations.

![Grid throughput and paired intervals by dataset, depth, seed and batch](results/throughput.png)

## Results

Eight models, each with 256 trees. Clean and missing-feature tests gave **zero class disagreements in 59,072 model–row conditions** for each certified method and stride. Full custom margins matched native margins. Models and variants reuse rows. Do not treat these as 59,072 independent observations. On clean inputs the reference itself made 2,125 classification errors. With 20% cell masking, this rose to 8,848. Reproducing a degraded model's output offers no protection against bad data.

| Clean workload | Native rows/s | Full C++ rows/s | Grid rows/s | Grid vs full | Grid vs native |
|---|---:|---:|---:|---:|---:|
| One row | 18,683 | 114,041 | 153,574 | 1.36× | 8.44× |
| 256 rows | 269,666 | 108,405 | 147,790 | 1.39× | 0.62× |

Columns report separate medians across eight configurations, including medians of within-case ratios. Rates measure only the timed inference path. The large single-row gap includes different interface and output costs. The more informative estimate for skipping work is the comparison to full traversal in the same C++ implementation. At one row the median of per-case p99s fell from 46.0 to 32.6 μs against that comparator, but only **five of eight** cases passed both speed and tail criteria against it. At 256 rows none passed against native.

| Common check interval of four, clean | Symmetric cap | Signed bounds | Grid | Grid near boundary | Grid trees skipped |
|---|---:|---:|---:|---:|---:|
| HTRU2 survey | 182.1 | 177.3 | 165.7 | 217.2 | 35.3% |
| MAGIC simulation | 230.9 | 226.0 | 222.3 | 253.0 | 13.1% |

Values are mean tree visits except the last column. Near means the closest tenth of rows to zero native margin. In that slice 43.1% of MAGIC cases needed every tree. On HTRU2 the grid used 164.0 trees for negative labels and 182.6 for positives. On MAGIC the corresponding means were 213.6 and 227.1. Missing inputs increased HTRU2 grid visits to 180.4 and decreased MAGIC visits to 215.8. The unsafe half model disagreed 855 times under masking.

**What does the extra table buy?** Against tuned signed bounds the grid's clean throughput ratios ranged from 1.02 to 1.23 for single rows and 0.94 to 1.24 for batches. Its table uses 17 times the memory and took 218–355 ms to build. On MAGIC, depth 3 and seed 17, the single-row ratio versus full was 1.058 with a paired 95% interval of 0.961–1.162. The lower bound missed the required 1.05. Even exact savings can be too small to justify a new execution path.

**Repeatability.** A second clean build and retraining reproduced the four deterministic CSV files byte for byte. Median clean ratios versus full were 1.39× and 1.38× for single and batched requests respectively. Against native they were 8.65× and 0.65×. The universal adoption gate failed on both runs. See [the decision](DECISION.md), [paired intervals](results/ratios.csv), [absolute timings](results/speed.csv) and [repeat measurements](repeat/).

## Reproduce

Run on x86-64 Linux with GCC 14, Python 3.12 and standard IEEE floating-point settings. The data files are included. Only dependency installation needs network access. Use a fresh output path and leave Python assertions enabled.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh reproduce.sh regenerated
for name in models audit prefix work
do
    cmp results/$name.csv regenerated/$name.csv || exit 1
done
~~~

Expect hardware, timing noise and validation-selected check intervals to affect latency and throughput. The four deterministic comparisons apply to the recorded toolchain. The two recorded runs share a host. For a quick review, use the standard-library check below before installing anything.

~~~sh
python check_evidence.py
~~~

## Implementation map

* [Evaluation plan](protocol.md), [method, proof and test boundaries](METHODS.md), [prior art and dataset credits](SOURCES.md).
* [bounds.py](bounds.py) converts a trained numerical tree model into a node array and safe suffix thresholds. [kernel.cpp](kernel.cpp) implements inference and the native C API comparison. [experiment.py](experiment.py) handles training, validation and timed requests.
* [verify.py](verify.py) checks the exits by completing extreme suffixes forward. [test_bounds.py](test_bounds.py) includes a rounding counterexample. [summarize.py](summarize.py) rebuilds paired intervals and the figure.
* [Primary measurements](results/) include per-call times, held-out row decisions, setup costs and validation records. The repeat directory stores the variable measurements only. The exact inputs are credited under [CC BY 4.0](SOURCES.md).

This is an AI-assisted experimental implementation. It has no production deployment history.
