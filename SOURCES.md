# Sources and scope

## Public inputs

The included CSVs are byte-for-byte copies of the indicated archive members, renamed only. Both datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution applies to each dataset and the corresponding derived audit rows. Derived measurements use float32 conversion, data splits, row indexing, masking, model outputs and aggregation. No affiliation or endorsement is implied. No private traffic, observations from an employer or personal records were used.

* R. Bock (2004), [MAGIC Gamma Telescope](https://doi.org/10.24432/C52C8B), UCI Machine Learning Repository. [Dataset card](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope) and [archive](https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip). Archive SHA-256 252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d. File magic04.data → data/magic.csv. Monte Carlo simulation, 19,020 rows, 10 features, g positive and h negative.
* R. Lyon (2015), [HTRU2](https://doi.org/10.24432/C5DK6R), UCI Machine Learning Repository. [Dataset card](https://archive.ics.uci.edu/dataset/372/htru2) and [archive](https://archive.ics.uci.edu/static/public/372/htru2.zip). Archive SHA-256 ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379. File HTRU_2.csv → data/htru.csv. Survey candidates, 17,898 rows, eight features, 1 positive and 0 negative. Retains carriage return line endings.

Both member hashes are enforced in experiment.py. Results use zero-based input row indices. Row splits do not rule out correlated observations from a common source. Neither data source captures real service timings or queues.

## Prior work and engineering context

* [Jang et al., Instance-Adaptive Lazy Inference for Tree Ensembles via Stability Surrogates and Residual-Capacity Certificates, 2026](https://doi.org/10.3390/math14132343), especially Corollary 1. The symmetric control adapts their binary remaining-capacity idea to fixed-order float32 by applying the same inverse operation as the other variants. Its tie handling and rounding differ from a strict real-valued inequality. This is a mechanism comparison, not a replication of their experimental results.
* [Dynamic Decision Tree Ensembles for Energy-Efficient Inference on IoT Edge Nodes](https://arxiv.org/abs/2306.09789) studies adaptive work and energy on edge hardware. Aggregate accuracy is insufficient for the per-input contract here. No energy measurement was available.
* [Devos et al., Compressing tree ensembles through Level-wise Optimization and Pruning, ICML 2025](https://proceedings.mlr.press/v267/devos25a.html) describes a different design space if changing the deployed ensemble is allowed.
* [NVIDIA forest inference engineering report](https://developer.nvidia.com/blog/supercharge-tree-based-model-inference-with-forest-inference-library-in-nvidia-cuml/) motivates testing batch size and representation. Its platform numbers do not transfer to this CPU.
* [XGBoost prediction guide](https://xgboost.readthedocs.io/en/stable/prediction.html), [C prediction API](https://xgboost.readthedocs.io/en/stable/dev/group__Prediction.html) and [model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) describe in-place inference, interfaces and serialization. This experiment is pinned to 3.1.3 and exercises the installed implementation directly.

The engineering contribution under test combines input-conditioned reachable leaf ranges with backward float32 thresholds and measures the difference between saving traversals and improving throughput. No claim of first invention. All study code and benchmark outputs are specific to this evaluation.
