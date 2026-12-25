# Self-consistency and a longer thinking answer

On the same 500 selected GSM8K questions, a new three-arm run scored **74.8% short greedy, 77.4% eight-answer voting, and 86.6% thinking greedy** with Qwen3-1.7B. Thinking minus voting was **+9.2 percentage points (95% paired CI [+5.6, +12.8])**. The frozen noninferiority rule passed.

This is an equal **maximum output allowance** comparison of thinking and voting, not equal actual tokens or compute. It changes both thinking mode and the per-answer cap. It does not isolate the effect of length alone.

## Verified longer-answer results

The T4 follow-up was reported completed on 25 October 2026 and recomputed from raw checkpoints on 26 October. Each arm covers all 500 questions.

| Arm | Correct | Accuracy | 95% bootstrap CI | Mean output tokens | Parse failure | Truncation |
|---|---:|---:|---:|---:|---:|---:|
| Short greedy | 374/500 | 74.8% | [70.8, 78.4]% | 156.3 | 0.2% | 0.2% |
| Eight-answer vote | 387/500 | 77.4% | [73.6, 81.0]% | 1267.0 | 0.0% | 3.2% |
| Thinking greedy | 433/500 | 86.6% | [83.6, 89.6]% | 1157.4 | 6.6% | 6.0% |

Vote truncation means any of its eight samples reaches the cap. Vote parse failure means no sample yields a parsed answer. All 30 truncated thinking outputs are among its 33 parse failures and count as wrong. Parsed, untruncated thinking accuracy is 433/467 = 92.7%, descriptive only.

Frozen rule in [PLAN.md](PLAN.md): “Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.” With seed 20261024 and 10,000 paired resamples, +5.6 exceeds -2, so **noninferiority is supported**. The interval also excludes zero in the positive direction; the criterion has not been replaced by a post-hoc rule.

Secondary descriptive paired differences: thinking minus greedy **+11.8 pp [8.2, 15.4]**; voting minus greedy **+2.6 pp [0.2, 5.0]**. All intervals here are 95%.

## Original run: a distinct comparison

The original greedy and voting accuracies were **74.4% (372/500)** and **79.0% (395/500)**. Their paired difference was **+4.6 pp [2.0, 7.2]**, with 34 voting-only successes and 11 greedy-only successes. Its original margin verdict remains **INCONCLUSIVE**: +4.6 is below +5, and a lower bound of +2.0 is not strictly above +2.0.

These baselines were regenerated for the follow-up. Original metadata records vLLM 0.32.0 and L4; the original script uses bfloat16 and different seeds. The new metadata records vLLM 0.8.5.post1, float16, and a pinned model revision, with T4 reported in the run notes. Torch and Transformers versions differ too. The original model revision is null. Sampling variation and stack differences can move scores, but their individual contributions cannot be inferred from these runs. Do not subtract an original-run baseline from new thinking accuracy.

## Selection and agreement

An exploratory analysis of the original saved samples found that order-averaged voting beat choosing one uniformly random saved sample by **3.69 pp [2.36, 5.04]**. A correct candidate existed on **439/500** questions; the original vote selected **395**. There were **61** absence failures and **44** selection failures. Among **326** unanimous votes, **24** were wrong. See [selection-audit](selection-audit/README.md) and [historical verification](verification/historical_verified_summary.json).

## Setup and limits

Nonthinking answers use a 512-token cap. Voting uses eight samples, temperature 0.7, top-p 0.95, top-k disabled; thinking greedy has a 4096-token cap. All arms share the question wording and final-answer parser. Missing thinking closure is scored wrong. Thinking greedy is not the model card's recommended sampling setup.

The new run uses one model, one dataset, and one generation seed configuration. The bootstrap is conditional on saved outputs, not a repeated-seed experiment. Questions are the unused remainder of earlier evaluations; model exposure is unknown. Follow-up rules were frozen after the original aggregate results were known. The original pilot gate was relaxed from below 2% to at most 2% after one failure in 50 training questions. Differences from earlier formatting experiments are not controlled prompt-effect estimates.

Output-token counts are measured. Per-arm latency and equal compute are not. No optimal serving-cost claim follows from these data.

## Files and reproduction

- [Verified raw-checkpoint summary](colab/results-colab/longer-answer-verified_summary.json), [definitions and provenance](colab/results-colab/longer-answer/README.md).
- [Completed GPU workflow](colab/README.md); run `python colab/verify_longer.py` for CPU-only recomputation.
- [Original summary](results/summary.json) and raw `results/b*.jsonl` are retained unchanged.
- [Number audit](verification/number_audit_2026-10-26.md), [technical writeup](writeup.md), [article](blog.md), and [issues](issues-found/README.md).

Source: https://github.com/nankris/self-consistency-clean
