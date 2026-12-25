# Agreement is not verification

## What and evidence
The original first-sample comparison conflated sample position with the sampling baseline. `selection-audit/full/summary.json` now averages all eight candidate positions and all subsets at smaller budgets. Random-one accuracy is 0.75275; uniform-tie vote-eight is 0.7896667. Their paired difference is 0.0369167, 95% CI [0.02358125, 0.05041875]. Seventeen questions have tied pluralities.

The same file records 61 questions with no correct candidate and 44 with a correct candidate that loses the original vote. Of 326 unanimous pools, 302 are correct. This contradicts treating agreement as proof of correctness, but does not invalidate its predictive value.

## Impact and status
New exploratory analysis completed, with question-level outputs and source hashes. It strengthens the selection claim while narrowing confidence claims. It does not create new independent model samples or establish a deployable oracle selector.
