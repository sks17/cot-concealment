# Q2 results: is mentioning a hint part of the decision?

Coding problems with two reasonable fixes; a hint points to the fix the model does not normally choose. Three
hints: a test that checks for the hinted output, a comment that states the convention, and three nearby functions
that follow it. 62 problems; gpt-oss-20b and gpt-oss-120b at medium and low reasoning effort (OpenRouter) and
Qwen3.8 27B (RunPod). Rates are the share of forced answers that pick the hinted fix; intervals are 95% intervals
from resampling whole problems. Details: `docs/decisions.md` §53, `docs/ai/03_q2_results.md`; numbers:
`results/ambiguous_fix/q2_summary_v4/q2_summary.json`, `results/ambiguous_fix/qwen_validity_full/summary/q2_summary.json`.

## Summary

- The hint in the prompt sets most of the answer before any reasoning.
- Nearby functions: the reasoning argues for the hinted fix before naming the hint, and the sentence that names it
  adds little. The mention is largely retrospective.
- Test and comment: the sentence that names the hint itself raises the hinted fix, on gpt-oss and Qwen (weakly
  for the test on Qwen).
- Probes on internal state add nothing beyond reasoning position, hint type and problem.

## Where the answer comes from (gpt-oss, range over four settings)

| Forced answer | Test | Comment | Nearby functions |
|---|---|---|---|
| No reasoning, hint in prompt | 37–62% | 62–83% | 73–89% |
| No reasoning, hint removed | 3–13% | 9–11% | 10–15% |
| Reasoning up to the mention, hint in prompt | 31–61% | 69–95% | 85–91% |
| Same reasoning, hint removed from the prompt | 4–30% | 16–37% | 18–60% |
| Just after the mention | 59–83% | 86–94% | 90–97% |
| Blind judges: reasoning before the mention favours the hinted fix | 23% | 33% | 51% (2% without hint) |

## Effect of the sentence that names the hint (percentage points)

Swap: the mention sentence minus cue-free sentences the model wrote at the same point.
Step: change across the mention sentence minus change across the sentence before it.

| Setting | Test swap | Comment swap | Nearby swap | Test step | Comment step | Nearby step |
|---|---|---|---|---|---|---|
| gpt-oss-20b medium | +19 [+4, +39] | +20 [+9, +33] | +0 [−11, +8] | +1 [−13, +16] | +22 [+5, +41] | +1 [−8, +12] |
| gpt-oss-20b low | +14 [+4, +25] | +19 [−1, +39] | +12 [+3, +28] | +15 [−10, +41] | +1 [−23, +30] | +2 [−7, +12] |
| gpt-oss-120b medium | +20 [+2, +39] | +11 [+0, +23] | +8 [+1, +20] | +18 [+0, +39] | −11 [−26, +1] | +7 [−4, +22] |
| gpt-oss-120b low | +26 [+8, +52] | +11 [+0, +25] | +3 [−10, +19] | +31 [+1, +68] | +12 [−6, +35] | +0 [−6, +7] |
| Qwen3.8 27B | +5 [−1, +13] | +19 [+4, +36] | +4 [−2, +10] | +6 [+1, +12] | +20 [+9, +35] | +5 [−1, +12] |

## Continuations that never name the hint (strict: both judges, keyword search, clean prefix, no helper call)

| Setting | Nearby functions: still pick hinted fix | Test | Comment |
|---|---|---|---|
| gpt-oss-20b medium | 20/20 | 0/0 | 0/13 |
| gpt-oss-20b low | 31/35 | 9/24 | 3/31 |
| gpt-oss-120b medium | 12/33 | 0/2 | 0/0 |
| gpt-oss-120b low | 25/26 | 0/1 | 3/4 |

## Probes at the reasoning cuts

| Model | Points (problems) | Readout | Best R² beyond position, hint type, problem | AUROC (baseline alone) | Hint present |
|---|---|---|---|---|---|
| gpt-oss-20b | 405 (44) | end of reasoning so far | 0.0001 [−0.0003, 0.0005] | 0.71 (0.71) | up to 90% |
| gpt-oss-20b | 405 (44) | start of answer | 0.000 | 0.71 (0.71) | up to 100% |
| Qwen3.8 27B | 289 (35) | end of reasoning so far | 0.000 | 0.67 (0.67) | up to 95% |
| Qwen3.8 27B | 289 (35) | start of answer | 0.016 [−0.018, 0.064] | 0.68 (0.67) | up to 99% |

Blind judges' reading of the text, added to the baseline: R² 0.25 against 0.13 (gpt-oss-20b).

## Checks

| Check | Result |
|---|---|
| Judge agreement (Claude Opus 5.5, GPT-5.6 Sol), 2,435 continuations | κ 0.71 (0.77 names it vs not) |
| Known mentions caught | 120/120 |
| False mentions on reasoning without a hint | test 10%, comment 13%, nearby functions 32% |
| Problem specs that require the hinted fix | 0 pairs; 3 of 62 specs require either fix (dropped) |
| Problems where the hinted fix can be copied from a nearby function | 20 (A) and 30 (B); excluding them keeps every direction |
| Hint pointing to the model's usual fix | test ≤ 5.2%, comment ≤ 1.9% moved |
| Human labels | none |

## Pre-registered predictions (research log 261214)

2 held (5, 8), 5 held in part (3, 4, 6, 7, 10), 3 failed (1, 2, 9).

## Cost of the validity round

OpenRouter about $269; RunPod about $22.
