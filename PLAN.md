# Self-consistency: selection, agreement, and a longer-answer baseline

## Follow-up plan — 2026-10-24

Existing aggregate results are known. The following rules are frozen before computing new item-level diagnostics. These are exploratory follow-ups on existing generations, not independent confirmation. Original results remain untouched.

### CPU: order-averaged voting versus random selection
Hypothesis: plurality voting improves on selecting a uniformly random answer from the same eight saved samples. Use all 500 questions, all subsets of size 1, 3, 5, and 8; average uniformly over tied winning answers, equivalent to averaging earliest-sample tie breaking over random orders. Primary diagnostic: vote-eight minus random-one, positive only if its paired question-bootstrap 95% lower bound exceeds zero. Secondary contrasts are descriptive, without significance claims. Use 10,000 paired resamples, seed 20261024, question as the unit. Pilot on 10 items before the full run. Expected compute below 2 CPU minutes and 300 MB. No new model inference. With n=500 and historical paired discordance 0.09, approximate 95% half-width is 2.6 points; this cannot resolve a 0.4-point margin gap. Headline changes if the random-one contrast includes zero: evidence for voting itself would be weak.

### CPU: answer availability and agreement ablation
Hypothesis: selection failures remain even when one of eight answers is correct. Count oracle availability (at least one correct sample), absence, and available-but-not-selected; compare observed earliest-tie vote and uniform-tie expectation. Report accuracy by fixed agreement bands: 8/8, 5–7/8, and at most 4/8 (denominator always eight including parse failures). Wilson intervals for band accuracy; paired bootstrap for oracle-minus-vote and tie-policy difference. All 500 questions; descriptive only, no tuned agreement thresholds or deployment policy. Expected compute below 1 CPU minute. Headline changes if remaining failures are mostly absent answers rather than selection losses. Oracle uses the answer key and is not a deployable baseline. These diagnostics explain answer selection, not internal reasoning or independent sample error probabilities.

### GPU: one longer thinking answer versus eight short answers
Hypothesis: thinking-mode greedy is no worse than vote-eight by more than 2 percentage points on the same 500 saved questions. Generate a fresh nonthinking greedy and eight-sample baseline alongside thinking greedy, pinned model and explicit sampling settings. Equal maximum output allowance: eight times 512 tokens versus one times 4096 tokens; report actual tokens separately and never call this equal measured compute. Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points. With paired discordance 0.10, n=500 gives roughly 2.8-point half-width; failure to pass is inconclusive, not evidence of inferiority. Historical selected items and model exposure preclude a fresh-data claim. The larger shifted-dataset proposal is deferred: it changes the question and requires validated grouping and answer normalization. Budget a T4 for at most 8 hours (14.4 estimated CU at 1.8 CU/hour), with 10-item timing pilot and checkpointing. If projected total exceeds this cap, stop without a confirmatory claim. No GPU results are available yet. A successful baseline could change the recommendation from sampling more answers to allowing one longer answer.


## 2026-10-26 results

The dated plan above remains the historical frozen text; its statement that GPU results were unavailable describes the planning date. Execution is now complete, reported on T4 on 25 October 2026, with raw-checkpoint verification on 26 October. Exact question text and gold-answer matching confirms all 500 original evaluation questions.

Frozen decision rule, unchanged: “Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.”

Using 10,000 paired question resamples, seed 20261024, thinking minus voting is +9.2 pp with 95% CI [+5.6, +12.8]. The lower bound +5.6 exceeds -2, so noninferiority is supported. The positive interval is reported without changing the success criterion. Accuracy is 74.8% greedy, 77.4% voting, and 86.6% thinking. Secondary descriptive differences (95% CIs): thinking minus greedy +11.8 pp [8.2, 15.4]; voting minus greedy +2.6 pp [0.2, 5.0].

Thinking parse failure is 33/500 (6.6%), including all 30 truncated outputs (6.0%); all count as wrong. Parsed, untruncated thinking accuracy is 433/467 (92.7%), descriptive only. Actual mean output tokens are 156.3 / 1267.0 / 1157.4, so this is equal maximum output allowance, not equal actual tokens or compute. The original-run baselines remain 74.4% / 79.0%; different stacks and seeds prevent an exact-replay interpretation.

Source: `colab/results-colab/longer-answer-verified_summary.json`; definitions and raw evidence: `colab/results-colab/longer-answer/README.md`. This comparison changes both thinking mode and per-answer allowance. One model, one dataset, one generation seed configuration; selected reused data and thinking greedy's departure from the model card's recommended sampling setup remain limitations. No claim about total session duration or equal measured compute follows from the saved checkpoint statistics.
