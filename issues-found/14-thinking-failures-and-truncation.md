# Thinking outputs can end before a usable final answer

## Evidence

Raw `colab/results-colab/longer-answer/batch_*.json` recomputed by `colab/verify_longer.py`: 33/500 thinking parse failures (6.6%), including all 30 truncated thinking outputs (6.0%). A missing closing reasoning delimiter is scored as no final answer. All these failures count as wrong in the 433/500 (86.6%) headline accuracy.

Parsed, untruncated thinking outputs score 433/467 (92.7%). This is a selected subset and is descriptive only, not a repaired headline score. The frozen scoring rule is unchanged.

Vote-level parsing failure is zero, while 29/4000 individual samples fail parsing. The 3.2% vote truncation rate means 16/500 questions have at least one truncated sample; it does not mean their vote must be wrong. There are 28/4000 truncated individual samples.

## Impact and resolution

Explicit denominators and scoring definitions now accompany results and the table. The overlap between thinking truncation and parsing failures prevents double counting. This is resolved as a reporting issue, not a generation-quality fix. No prompt, cap, parser, or decoding parameter was retuned using the observed results.
