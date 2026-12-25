# One longer thinking answer beat eight short answers

*On 500 GSM8K questions, Qwen3-1.7B scored 86.6% with one thinking answer versus 77.4% with voting. The output caps matched; actual token use did not.*

I started by asking whether voting over several answers helped a small model solve math problems. It did. Then I tested the alternative I had left out: give the model room for one longer thinking answer.

That changed what I would test first. It also left my earlier warning intact: repeated agreement is not a correctness check.

> **The short version**
>
> In the new run, thinking greedy scored **86.6%**, eight-answer voting **77.4%**, and short greedy **74.8%**, on the same **500 questions**. Thinking minus voting was **+9.2 percentage points**, with a paired **95% CI of +5.6 to +12.8**.
>
> This passes my frozen noninferiority rule. It is a comparison of equal maximum output allowance, not equal actual tokens or compute. Voting still helped over short greedy; allowing one longer thinking answer helped more here.

## What I tested

I used Qwen3-1.7B on GSM8K math word problems. Self-consistency means sampling several answers, extracting their final numbers, and choosing the most frequent one. This is a plurality vote; the winner need not have a majority.

The new run generated short greedy answers with thinking off, eight nonthinking samples at temperature **0.7** and top-p **0.95**, and one thinking-mode greedy answer. Each short answer could use **512 output tokens**. The thinking answer could use **4,096**, matching the voting arm's total cap. Greedy decoding used temperature zero.

All arms received the same instruction to solve briefly and conclude with “The answer is [number].” Unparsed samples did not vote; ties went to the earliest sample. A thinking output without its closing reasoning delimiter had no accepted final answer.

I checked every question and gold answer against the saved main evaluation. These were the same selected questions, not a fresh test set.

## Results: one longer answer versus eight short answers

![Longer-answer results](verification/longer-answer-results.png)

*New run; n=500 per arm. Accuracy intervals are question-bootstrap 95% intervals. Tokens are mean output tokens per question, summed across all eight samples for voting.*

The frozen rule in `PLAN.md` was:

> “Paired 10,000-question bootstrap; support noninferiority only if lower bound of thinking minus voting exceeds -2 points.”

I used **10,000 paired resamples**, with bootstrap seed **20261024**. Thinking minus voting was **+9.2 points [5.6, 12.8]**. The lower bound exceeds **−2**, so **noninferiority is supported**. The interval also lies above zero; that is an observed positive difference, without changing the frozen success criterion.

The secondary comparisons were thinking minus short greedy, **+11.8 points [8.2, 15.4]**, and voting minus short greedy, **+2.6 points [0.2, 5.0]**. Both intervals are **95%** and descriptive.

Thinking had **33 parse failures (6.6%)**, including all **30 truncated outputs (6.0%)**. All were counted as wrong in the headline score. Among parsed, untruncated outputs, it scored **433/467, or 92.7%**. That last number is descriptive only: excluding failures makes the denominator easier and does not replace full-sample accuracy.

### Why these baselines differ from my earlier numbers

The original run scored **74.4%** for greedy and **79.0%** for voting: **+4.6 points [2.0, 7.2]**, a paired **95% CI**. Its original rule required at least **+5 points** and a lower bound strictly above **+2**. Both conditions failed, leaving the practical-margin verdict inconclusive.

The new scores, **74.8%** and **77.4%**, come from regenerated answers. Saved metadata records an original L4 run using vLLM **0.32.0**, versus the T4 follow-up's vLLM **0.8.5.post1**; the scripts also use different precision and seed settings. The original model revision was not recorded; the follow-up pins it.

This is a different inference stack and run. Sampling variation can move the voting score; runtime differences can affect greedy outputs too. I cannot isolate how much each change contributed. Every new thinking comparison uses its own concurrently generated baselines, never the old voting score.

## Why it happens

The earlier saved samples distinguish finding a correct candidate from selecting it. A correct answer appeared somewhere among the eight samples on **439 questions**, but voting selected correctly on **395**. Its errors split into **61** questions with no correct candidate and **44** where a correct candidate lost.

Voting itself added value: averaging over sample order and tied winners beat choosing a random saved sample by **3.69 points [2.36, 5.04]**, a paired **95% CI**. That analysis reuses the original generations.

![Original-run agreement groups](selection-audit/full/agreement.png)

*Original run only. Agreement groups use all eight samples as the denominator. Intervals are Wilson 95% intervals; the groups are descriptive.*

Even unanimous votes were wrong on **24 of 326 questions**. Repeated sampling can repeat a mistake. A longer thinking answer may allow more intermediate work, but this experiment does not identify the internal cause of its gain. It changes both thinking mode and the per-answer cap; it does not isolate length alone.

## What surprised me

I expected the longer-answer comparison to clarify whether voting was worth its token budget. I did not expect such a clear separation in this saved sample, despite thinking's formatting failures and unfinished traces.

Thinking used **1,157.4 output tokens per question**, versus **1,267.0** for voting and **156.3** for short greedy. It scored higher while emitting fewer tokens than voting. That is useful evidence for choosing my next baseline, but output-token totals are not a latency or serving-cost benchmark.

## Before you quote these numbers

**One model, one dataset, one generation seed configuration in the new run.** There are no repeated-seed trials. The bootstrap varies questions conditional on saved outputs; it does not measure variation across new generation seeds or deployments.

**These follow-ups reuse selected data.** The questions were the unused remainder of earlier evaluations. GSM8K is public, model exposure is unknown, and the follow-up rules were frozen after the original aggregate results were known.

**Thinking greedy is not the model card's recommended sampling setup.** This tests a specific baseline, not the best possible thinking configuration.

**The original pilot gate changed after it failed.** One greedy parse failure in **50** training questions was exactly **2%**. I relaxed “below” to “at most” that rate and restarted. That history still limits how cleanly I can describe the original protocol.

**Equal caps are not equal compute.** Thinking and voting differ in actual tokens, batching, and execution. I have no controlled per-arm latency comparison.

## So what?

I would put a longer thinking answer beside voting before deciding to generate multiple candidates. On this model and these questions, it is the stronger baseline.

I would also inspect extraction failures, retain them in the denominator, and measure paired differences on the same questions. If I already had a pool of candidates, I would separately count missing correct answers and correct answers lost by selection. Agreement can guide further checking; it cannot replace an external correctness check.

The [source repository](https://github.com/nankris/self-consistency-clean) contains the raw answers, original results, selection diagnostics, and verified longer-answer summary under `colab/results-colab/`.

Thanks for reading Tech in General!
