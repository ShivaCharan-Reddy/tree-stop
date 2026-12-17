# Decision record · Keep the native batch path

**Status** — Reject a blanket switch. Consider a shadow test only for recurring single-candidate calls returning a fixed threshold bit. The operator would own an additional model representation and its validation pipeline. The review team would bear any change in routing.

## Decision and alternatives

1. Native in-place prediction remains the default. It won on throughput at 256 rows in all clean comparisons. The benchmark does not locate the crossover batch size.
2. A simpler custom full traversal already reduced single-call overhead here. Use it as a control before attributing any gain to stopping.
3. If exact custom execution is justified, measure signed bounds before adding a two-feature grid. The latter saved only 3.6 more trees on average on clean MAGIC at stride four. The grid had a negative batch throughput result versus signed bounds in at least one case.
4. Fixed truncation is cheap but changes the model. Training a smaller ensemble or altering the feature representation requires a new model acceptance process.

The predeclared grid gate required zero audited disagreements, exact full margins, a lower paired throughput limit above 1.05 and p99 no higher than 105% of each comparator in every clean case within a regime. Neither regime passed. Single-row MAGIC depth 3 seed 41 had a p99 ratio of 1.076 versus full, and at batch 256 the fastest relative case still achieved only 79.2% of native throughput on the first run. The gate results are in ratios.csv. The speed_gate field is per comparator. A single pass does not approve a regime.

## If evaluated for a real service

Freeze the model, feature schema, base margin, score threshold, binary, compiler modes, missing-value convention and table hash as a unit. Keep native prediction warm. Compare shadow decisions on a representative, authorized non-sensitive replay before serving. Require the full gate again, stable performance with missing inputs, a longer tail sample and the actual service latency objective including queueing. Reject unknown formats, infinities, unsupported arithmetic or a request for probabilities. Disable the custom path on any mismatch, artifact drift, schema change, tail regression or telemetry loss. Revert atomically to native with the same model. A bad input distribution should also trigger a data-quality review.

## What remains unresolved

Would a vectorized or compiled full baseline erase the single-row advantage? At what traffic rate does batching beat a class-only path after queueing? Would restricting features by expected capacity reduction rather than root frequency help under drift? Does the setup cost amortize over a model's lifetime? A rough lower bound for break-even calls is table build time divided by mean time saved per call, only where positive. Use actual request mix and include operational costs before relying on that estimate. No tests here compare training optimizers, ternary operators, quantization, GPU power or energy.
