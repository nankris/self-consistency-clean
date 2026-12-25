# Completed longer-answer results

- `longer-answer-results.zip`: retained downloaded archive.
- [`longer-answer/README.md`](longer-answer/README.md): extracted raw checkpoints, metric definitions, provenance, and interpretation.
- [`longer-answer-verified_summary.json`](longer-answer-verified_summary.json): CPU recomputation from all raw per-item batches, verified 26 October 2026.

All 500 original evaluation questions match exactly. Accuracy: short greedy 74.8%, voting 77.4%, thinking greedy 86.6%. Thinking minus voting: +9.2 pp, 95% CI [+5.6, +12.8]. The frozen noninferiority rule is supported; see the checkpoint README for the verbatim rule and limitations. Recompute with `python colab/verify_longer.py` from the repository root.
