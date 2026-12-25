# Selection audit

Exploratory CPU experiments on saved model generations. The frozen rules are in ../PLAN.md. Run `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python selection-audit/analyze.py` from the repository root. Add `--pilot` for ten items. No generation or model loading occurs.

All subsets are enumerated. A tied plurality receives fractional correctness equal to the fraction of tied answers that are correct; this averages earliest-sample tie breaking over random sample orders. Random-one accuracy is the mean of eight correctness indicators per question. Question-level bootstrap intervals condition on these saved samples and do not measure repeat-generation seed uncertainty. The oracle is an unattainable answer-key-assisted upper bound. Source hashes, per-item derived outputs, compute, and summary statistics are saved separately for pilot and full runs.
