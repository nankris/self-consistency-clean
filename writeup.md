# Voting and one longer thinking answer: technical results

## Completed longer-answer comparison

The raw T4 checkpoints cover exactly the same 500 questions, question texts, and gold answers as `colab/questions.json` and the original evaluation. Verification also checks the data SHA-256 against metadata, uniqueness, and eight saved samples per question. No inference was rerun.

| Arm | Correct / n | Accuracy, 95% bootstrap CI | Mean output tokens | Parse failures | Truncated questions |
|---|---:|---:|---:|---:|---:|
| Greedy | 374/500 | 74.8% [70.8, 78.4] | 156.284 | 1 (0.2%) | 1 (0.2%) |
| Vote-eight | 387/500 | 77.4% [73.6, 81.0] | 1267.028 | 0 (0.0%) | 16 (3.2%) |
| Thinking greedy | 433/500 | 86.6% [83.6, 89.6] | 1157.420 | 33 (6.6%) | 30 (6.0%) |

Source: `colab/results-colab/longer-answer-verified_summary.json`, recomputed by `colab/verify_longer.py` from every `batch_*.json`; the downloaded `comparison_summary.json` was consulted only after recomputation. All claimed rounded numbers matched.

The frozen rule from `PLAN.md` is: “Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.” The paired difference is **+9.2 pp, 95% CI [+5.6, +12.8]**. Since +5.6 > -2, noninferiority is supported. The observed interval lies above zero; this does not redefine the frozen criterion.

Secondary descriptive contrasts are thinking minus greedy **+11.8 pp [8.2, 15.4]** and voting minus greedy **+2.6 pp [0.2, 5.0]**, both 95% intervals. Use 10,000 percentile bootstrap draws, seed 20261024, NumPy default_rng int64 indices over questions in sorted batch-file order. All arms and contrasts share those indices. No multiplicity correction is applied to descriptive comparisons.

## Scoring and actual output use

The saved parser canonicalizes numbers; unparsed samples cannot vote. Plurality ties favor the earliest sample. Thinking requires a closing `</think>` delimiter before its final answer is accepted. No headline observation is excluded. All 30 truncated thinking outputs are among the 33 parse failures and are wrong. Among parsed, untruncated thinking items, 433/467 = 92.7195% are correct. This selected denominator is descriptive only.

Vote-level parse failure is 0/500, but individual sampled-output parsing failures are 29/4000. Vote truncation counts questions with any truncated sample: 16/500; 28/4000 individual samples truncate. The two definitions must not be interchanged.

Thinking and voting share a maximum output allowance of 4096 tokens per question: one times 4096 versus eight times 512. Short greedy is capped at 512. Actual output totals are 578,710 thinking tokens, 633,514 voting tokens, and 78,142 short-greedy tokens. Thinking/voting output volume is 0.913492. Neither the cap nor emitted-token volume establishes equal compute or per-arm latency. The treatment changes thinking mode as well as the cap.

## Reconcile the original run

Original `results/summary.json` reports 372/500 greedy (74.4%) and 395/500 voting (79.0%), a paired +4.6 pp [2.0, 7.2] with the original bootstrap seed. These numbers were independently reproduced into `verification/historical_verified_summary.json` from raw `results/b*.jsonl`.

The original rule required at least +5 pp and a 95% lower bound strictly above +2 pp, plus low parsing failure rates. Both effect conditions failed. The original verdict remains INCONCLUSIVE, not a passed margin test.

`results/metadata.json` records vLLM 0.32.0, torch 2.13.0, Transformers 5.19.0, L4 hardware, and a null model commit. `scripts/colab_runner.py` specifies bfloat16 and the original seed schedule. The follow-up metadata records vLLM 0.8.5.post1, torch 2.6.0, Transformers 4.51.3, float16, a pinned model revision, and a different seed schedule; T4 hardware is reported in the run notes. The question set and prompt match, but this is not an exact replay. Sampling variation can affect voting; stack changes can affect even greedy outputs. Causal attribution of drift is unresolved. All thinking contrasts use within-follow-up baselines.

## Original selection diagnostics

On the original generations, random-one accuracy was 75.275% and order-averaged vote-eight 78.9667%. Their paired difference was +3.6917 pp [2.3581, 5.0419]. A correct candidate existed on 439 items, with 61 absence failures and 44 available-but-lost failures. Unanimity occurred on 326 items, with 302 correct and 24 wrong. These are exploratory diagnostics, not independent replication; see `selection-audit/full/summary.json` and the separate historical verification.

## Limits

One model, one dataset, one new generation seed configuration. Questions were selected as the unused remainder of earlier evaluations, not randomly sampled or demonstrably unseen in model training. Bootstrap uncertainty is conditional on the saved generations. Thinking greedy is not the model card's recommended sampling setup. The original training pilot gate was changed from below 2% to at most 2% after 1/50 greedy failures. Low parser failure rates do not prove every extracted answer is semantically correct. Follow-up rules were frozen after original aggregate results were known. No universal optimal sample budget, controlled prompt-effect estimate, or serving-cost multiplier is established.
