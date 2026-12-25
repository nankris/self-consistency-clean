# Longer-answer comparison: executed

The T4 follow-up was reported completed on 25 October 2026. Raw checkpoints were verified on 26 October: all 500 question texts and gold answers match `questions.json` and the original main evaluation. The zip is retained; extraction is in `results-colab/longer-answer/`.

Verified accuracy: **greedy 74.8%, vote-eight 77.4%, thinking greedy 86.6%**. Thinking minus vote is **+9.2 pp, 95% CI [+5.6, +12.8]**. Thinking minus greedy is +11.8 pp [8.2, 15.4]; vote minus greedy is +2.6 pp [0.2, 5.0], descriptive 95% intervals.

Frozen rule in `../PLAN.md`: “Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.” With 10,000 draws and seed 20261024, noninferiority is supported. Mean output tokens are 156.3 / 1267.0 / 1157.4. Thinking parse failures are 6.6%; truncation is 6.0%; all count as wrong. Parsed, untruncated thinking accuracy is 433/467 = 92.7%, descriptive only.

## Reproduce verification without a GPU

From the repository root, run `python colab/verify_longer.py`. Dependencies: NumPy and the standard library. The script caps numerical-library threads at two. It reads raw batch files, retains original data and summaries, checks identities and metadata hash, and writes `results-colab/longer-answer-verified_summary.json` and `../verification/longer-answer-items.jsonl` (paths relative to this directory).

See [the checkpoint README](results-colab/longer-answer/README.md) for scoring definitions, full results, hashes, and limitations. `analyze_longer.py` is the original downloaded-results analyzer; running it would rewrite the original comparison summary, so use the verifier for an audit.

## Recorded generation configuration

`longer-answer-bundle.zip` preserves the prepared generation scripts, parser, and questions. The saved stack is vLLM 0.8.5.post1, torch 2.6.0, Transformers 4.51.3, NumPy 1.26.4, float16, with a pinned model revision. The generation setup used a separate Python 3.12 virtual environment to accommodate the pinned vLLM package. No dependency installation or model inference is needed for this verification.

`longer_answer.py` checkpoints batches and verifies configuration on resumption. Its timing pilot and total-generation guard remain part of the original procedure. Saved metadata does not provide a controlled per-arm latency measurement or a complete setup/session timing audit.

Thinking greedy is not the model card's recommended sampling setup. Equal maximum output allowances (eight times 512 versus one times 4096) do not mean equal actual tokens or compute. One model, one dataset, one generation seed configuration; reused selected questions. The original 74.4% / 79.0% baselines used a different stack, precision, and seed schedule with unrecorded model revision. Sampling variation and runtime changes are possible causes of drift, not isolated causal estimates.
