# Equal maximum output allowance does not match actual compute

## Evidence

The frozen comparison gives voting eight times 512 output tokens and thinking one times 4096. Verified actual means are 1267.028 voting and 1157.420 thinking tokens per question; short greedy uses 156.284. Total output counts are 633,514, 578,710, and 78,142 respectively. Sources: checkpoint token fields and `colab/results-colab/longer-answer-verified_summary.json`.

## Impact and resolution

The article and docs say equal maximum output allowance, not equal actual tokens or compute. Saved batch duration combines arms and does not establish a controlled per-arm latency ratio. Thinking mode and the per-answer cap change together, so the comparison does not isolate answer length. Higher accuracy with fewer emitted tokens than voting is an observation, not a proof of lower serving cost. Resolved as a reporting issue; compute and latency attribution remain unmeasured.
