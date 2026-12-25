# Baselines changed between generation runs

## Evidence

Original `results/summary.json`: greedy 74.4%, voting 79.0%. Independently regenerated answers in `colab/results-colab/longer-answer-verified_summary.json`: greedy 74.8%, voting 77.4%. All 500 question texts and gold answers match.

Original metadata records vLLM 0.32.0, torch 2.13.0, Transformers 5.19.0 and null model commit; the original script uses bfloat16 and a different seed schedule. Follow-up metadata records vLLM 0.8.5.post1, torch 2.6.0, Transformers 4.51.3, float16, and a pinned revision. Original L4 hardware is recorded; follow-up T4 is reported in the run notes.

## Impact and resolution

Sampling variation and inference-stack differences can move scores; their separate contributions cannot be identified here. Greedy is deterministic conditional on its runtime, not across arbitrary stacks. New thinking contrasts must use concurrently generated baselines. The article and result docs now distinguish the runs explicitly. Resolved as a reporting issue; causal attribution remains unmeasured. Original results and raw data are retained.
