# Token cost, historical timing, and model revision

## What and evidence
`results/metadata.json` records a null model commit. Exact historical model revision cannot be reconstructed from that file. `results/timing.json` reports 14 GPU-run minutes but its start/end stamps span longer than its 56-minute activity total. Session durations and costs should not be reverse-engineered into per-arm latency measurements.

`selection-audit/full/summary.json` counts 78,808 greedy output tokens and 631,049 sampled output tokens: 8.0074 times as many. This is output-token volume, not a measured wall-clock or total FLOP multiplier. Earlier narrative files called the strict lower-bound condition met even though +2.0 is not strictly above +2.0.

## Impact and fix/status
The current article uses measured output tokens, labels the timing-file value as reported, and explicitly records both margin-rule misses. Historical result files remain intact. The pinned-revision three-arm GPU follow-up in `colab/` is complete; its raw checkpoints were verified on 26 October 2026. It compares maximum output allowances and reports actual output tokens, not equal measured compute. The larger shifted-dataset replication remains deferred.
