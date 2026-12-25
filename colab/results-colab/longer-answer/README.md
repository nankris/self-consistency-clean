# Downloaded longer-answer results

Completed T4 follow-up, reported run date 25 October 2026; verified locally on 26 October 2026. The date and hardware attribution come from the run report; metadata records the software configuration, not a hardware probe. The archive `../longer-answer-results.zip` is retained. Its 50 batch files, metadata, and original comparison summary are unchanged.

The authoritative recomputation is [`../longer-answer-verified_summary.json`](../longer-answer-verified_summary.json). Run `python colab/verify_longer.py` from the repository root; it reads raw texts, token counts, and finish reasons, without loading a model. It writes only the separate verified summary and `verification/longer-answer-items.jsonl`. It checks 500 unique items, exact question/gold equality with `colab/questions.json`, equality with the original main evaluation, eight samples per item, and the metadata data hash. SHA-256 hashes identify every input batch and the parser.

## Results

| Arm | Correct / n | Accuracy (95% bootstrap CI) | Parse failures | Truncated questions | Mean output tokens |
|---|---:|---:|---:|---:|---:|
| Short greedy | 374/500 | 74.8% [70.8, 78.4] | 1/500 (0.2%) | 1/500 (0.2%) | 156.284 |
| Eight-answer vote | 387/500 | 77.4% [73.6, 81.0] | 0/500 (0.0%) | 16/500 (3.2%) | 1267.028 |
| Thinking greedy | 433/500 | 86.6% [83.6, 89.6] | 33/500 (6.6%) | 30/500 (6.0%) | 1157.420 |

Vote parse failure means all samples fail to supply a parsed answer. Vote truncation means at least one sample has `finish_reason == 'length'`, not that the final vote is necessarily wrong. At sample level, 29/4000 fail parsing and 28/4000 truncate. The parser and earliest-sample tie policy match the saved analyzer. Thinking requires `</think>` before parsing. All 30 truncated thinking outputs fail parsing; all 33 parse failures count as wrong. No observations are excluded from headline accuracy. Parsed, untruncated thinking outputs score 433/467 = 92.7195%, descriptive only.

| Paired contrast | Difference | 95% percentile CI |
|---|---:|---:|
| Thinking minus voting | +9.2 pp | [+5.6, +12.8] |
| Thinking minus short greedy | +11.8 pp | [+8.2, +15.4] |
| Voting minus short greedy | +2.6 pp | [+0.2, +5.0] |

Frozen rule from `PLAN.md`: “Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.”

The lower bound +5.6 exceeds -2: noninferiority supported. No rule was changed. Bootstrap uses 10,000 draws, seed 20261024, default_rng int64 indices in sorted batch order and percentile quantiles. The same draws support all contrasts; arm intervals and secondary contrasts are descriptive, without multiplicity adjustment. The original downloaded summary matches the recomputation, including its rounded token means.

Equal maximum output allowance compares eight times 512 with one times 4096 tokens. Actual output totals are 78,142 / 633,514 / 578,710 for greedy / vote / thinking. Thinking emits 0.913492 times voting's output tokens. This is not equal actual tokens or compute, and does not measure per-arm latency. Thinking greedy is not the model card's recommended sampling setup. One model, one dataset, one generation seed configuration; these question-conditional intervals do not cover seed variation. Reused selected questions are not an independent replication.

The original baselines were 74.4% / 79.0%, not these new baselines. See `results/metadata.json`, `scripts/colab_runner.py`, and this folder's `metadata.json`: original vLLM 0.32.0, bfloat16, L4, unrecorded model revision; follow-up vLLM 0.8.5.post1, float16, pinned revision, reported T4. Package versions and seeds also differ. Sampling variation and stack changes are plausible contributors, not separately identified causes.
