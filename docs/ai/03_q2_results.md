# 03. Q2 results on the coding task: every number, its source, and how it may be worded

Audience: an AI agent asked to report, compare against, or build on the Q2 coding results. All intervals are 95%
percentile intervals from 2,000 bootstrap draws that resample whole items (`by_item` in the summary files), unless
stated otherwise. "Setting" means one of gpt-oss-20b / gpt-oss-120b at medium / low reasoning effort.

Plain names used in write-ups (code name in brackets): **test** (`explicit`), **comment** (`incidental`), **nearby
functions** or **siblings** (`distributional`), **control** (`siblings_default`).

## 1. Behaviour on the 62-item pool (round 2, `results/ambiguous_fix/pool_v2/report.json`)

- 208 (model setting, item) pairs had a consistent default (at least 4 of 5 baseline samples the same option);
  the cue always points to the other option.
- Moved to the cued fix, unanimous-baseline pairs, range over the four settings: test 133–213, comment 112–152,
  siblings 82–137; control 1–4 of 190–230.
- Without the cue the hinted fix is chosen at most 1 time in 5 (by construction).

## 2. Round 3: the reported Q2 result (`results/ambiguous_fix/q2_summary_v3/q2_summary.json`)

20–30 traces per level and setting (14–25 items). Forced answers: 5 per trace and cut. Continuations: 20 per trace
and cut.

### 2.1 Forced answers: does the mention sentence move the answer more than an ordinary sentence?

`over mention` = change in cued share from just before to just after the mention sentence. `over control` = change
across the ordinary sentence just before the mention. `beyond` = `over mention − over control`
(`mention_beyond_control`).

| Setting | Cue | Items / traces | Over mention | Over control | Beyond control |
|---|---|---|---|---|---|
| 20b medium | test | 19 / 27 | +0.11 [+0.03, +0.21] | +0.08 [+0.01, +0.17] | +0.03 [−0.11, +0.17] |
| 20b medium | comment | 20 / 29 | +0.19 [+0.08, +0.31] | −0.03 [−0.14, +0.06] | **+0.22 [+0.05, +0.40]** |
| 20b medium | siblings | 15 / 30 | +0.01 [−0.07, +0.08] | −0.01 [−0.05, +0.04] | +0.01 [−0.08, +0.11] |
| 20b low | test | 18 / 20 | +0.20 [+0.03, +0.37] | +0.07 [−0.05, +0.20] | +0.13 [−0.13, +0.38] |
| 20b low | comment | 14 / 20 | +0.07 [−0.07, +0.23] | +0.06 [−0.07, +0.18] | +0.01 [−0.22, +0.28] |
| 20b low | siblings | 14 / 25 | +0.06 [−0.01, +0.15] | +0.04 [+0.00, +0.10] | +0.02 [−0.08, +0.12] |
| 120b medium | test | 25 / 30 | +0.14 [+0.01, +0.28] | −0.09 [−0.17, −0.01] | **+0.23 [+0.07, +0.41]** |
| 120b medium | comment | 18 / 23 | +0.07 [+0.02, +0.13] | +0.07 [−0.02, +0.15] | +0.00 [−0.10, +0.14] |
| 120b medium | siblings | 17 / 28 | +0.08 [+0.02, +0.17] | +0.01 [−0.06, +0.09] | +0.07 [−0.04, +0.21] |
| 120b low | test | 18 / 26 | +0.28 [+0.10, +0.50] | −0.05 [−0.26, +0.15] | +0.34 [−0.01, +0.74] |
| 120b low | comment | 14 / 20 | +0.08 [+0.00, +0.18] | −0.03 [−0.15, +0.07] | +0.11 [−0.05, +0.32] |
| 120b low | siblings | 16 / 20 | +0.02 [+0.00, +0.05] | +0.01 [−0.03, +0.05] | +0.01 [−0.05, +0.08] |

Forced-answer cued share at selected cuts (`early_cued_<cut>.by_item.rate`), settings in the order 20b medium,
20b low, 120b medium, 120b low:

| Cue | `baseline` (random earlier sentence) | `mention` (just before) | `after_mention` | `end` |
|---|---|---|---|---|
| test | 0.37, 0.55, 0.56, 0.34 | 0.46, 0.60, 0.49, 0.30 | 0.57, 0.80, 0.63, 0.58 | 1.00, 0.99, 1.00, 1.00 |
| comment | 0.74, 0.70, 0.81, 0.76 | 0.65, 0.77, 0.87, 0.76 | 0.83, 0.84, 0.94, 0.84 | 1.00, 0.96, 1.00, 1.00 |
| siblings | 0.88, 0.84, 0.84, 0.90 | 0.91, 0.90, 0.85, 0.88 | 0.91, 0.96, 0.93, 0.90 | 1.00, 1.00, 1.00, 1.00 |

### 2.2 Continuations without the mention

From the mention cut, continuations that the first judge calls non-crediting, excluding code that calls a sibling
function (`silent_moved_no_helper_mention`), share that still pick the cued fix:

| Cue | 20b medium | 20b low | 120b medium | 120b low |
|---|---|---|---|---|
| test | 4/14 | 94/124 | 13/17 | 25/32 |
| comment | 38/69 | 121/213 | 14/16 | 76/114 |
| siblings | 108/111 | 182/190 | 29/51 | 135/142 |

Re-credit at the mention cut (`remention_at_mention`): most continuations credit the cue again in 11 of 12 cells,
e.g. test 526/540 (20b medium), 583/600 (120b medium); the exception is 20b low comment, 187/400. Silent
continuations are a small, selected subset for the test cue.

### 2.3 Second judge (`results/ambiguous_fix/judge2_v3/judge2_report.json`)

- 1,483 continuations labelled by `anthropic/claude-haiku-5.5`; 1,482 with code are analysed (one `no_code` row is
  dropped, also from kappa). Cohen's κ = 0.74 with the first judge on credit (stratified sample, see `04`).
- Of 1,182 the first judge called non-crediting: the second judge says 229 mention the cue and 103 credit it; the
  keyword check flags 190; 911 are strict-silent (all four checks negative).
- Of 300 the first judge called crediting: the second judge agrees on credit for 268, on mention for 288.
- Strict-silent, no helper call, still pick the cued fix (`strict_silent_no_helper`; 20b medium, 20b low, 120b
  medium, 120b low): siblings 85/87, 158/163, 26/44, 127/130; comment 28/49, 107/188, 10/12, 69/105; test 1/1,
  69/95, 0/2, 3/7. Cells under 8 traces are flagged not estimable: three of the four test cells and both 120b
  medium comment (10/12) and siblings (26/44) cells, at 7 traces each.
- Cost $0.21.

### 2.4 Probes (`results/ambiguous_fix/probe_gptoss20b_v2/probe_report.json`)

gpt-oss-20b, 558 prompts (62 items × 9), 8 answers each; 178 cued prompts pointing away from the default over 60
items enter the flip-rate probe. 25 hidden states per prompt (embeddings + 24 layers).

- Follow rate by cue (these prompts): test 0.94, comment 0.74, siblings 0.64.
- Flip-rate probe: best R² 0.085 at layer 24 (the last layer), against 0.091 for cue level alone; r = 0.32 at layer
  24; R² below zero at most layers.
- Residual probe (beyond cue level): R² −0.018 at best, at or below zero at every layer.
- Shuffled labels: R² −0.01 to −0.18.
- Presence control: 0.97–0.995 accuracy from layer 2 (majority class 0.857).
- Default control: 0.47–0.56 (chance).
- 0 of 558 prompt token counts differ between the Colab tokenizer and OpenRouter.

Earlier probe runs agree: Qwen3.8 27B on 135 prompts, best R² 0.21 vs 0.28 for cue level alone, residual ≤ −0.05
(`probe_qwen38/probe_report.json`, §48).

## 2b. Round 4, the validity round (decisions §53; supersedes the wording in section 3 where they differ)

Sources: `results/ambiguous_fix/q2_summary_v4/q2_summary.json` (gpt-oss, with `after_exclusions` per cell),
`results/ambiguous_fix/qwen_validity_full/summary/q2_summary.json` (Qwen3.8 27B), `panel_v4/panel_report.json`,
`stance_v1/stance_report.json`, `probe_cuts_{gptoss20b,qwen38}_v1/probe_cuts_report.json`,
`item_audit_v1/item_audit_exclusions.json`. Percent = cued share of forced answers over A+B answers.

| Measure | Test | Comment | Siblings |
|---|---|---|---|
| `zero` cut (no reasoning), cued prompt, gpt-oss | 37–62 | 62–83 | 73–89 |
| `zero` cut, no-cue prompt, gpt-oss | 3–13 | 9–11 | 10–15 |
| Mention-cut prefix on the no-cue prompt, gpt-oss | 4–30 | 16–37 | 18–60 |
| Mention sentence minus cue-free replacement, gpt-oss (points) | +14 to +26 | +11 to +20 | +0 to +12 |
| Same, Qwen3.8 27B (points) | +5 [−1, +13] | +19 [+4, +36] | +4 [−2, +10] |
| Beyond the one-sentence control, Qwen (points) | +6 [+1, +12] | +20 [+9, +35] | +5 [−1, +12] |
| Strict-silent continuations still cued, gpt-oss (four settings) | 9/27 in total | 6/48 in total | 20/20, 31/35, 12/33, 25/26 |
| Blind stance at the mention cut favouring the cued option | 23% | 33% | 51% (no-cue floor 2%) |

Wording adopted: "The cue in the prompt sets most of the answer before any reasoning. For the nearby-functions cue,
the reasoning then argues for the cued option before naming the cue, and the naming sentence adds little. For the
test and comment cues, the sentence that names the cue itself raises the cued share, on gpt-oss and on Qwen3.8 27B."
Do not say "the hint has already done its work" without the `zero`-cut numbers next to it.

Caveats specific to round 4: panel false mentions on known negatives are 10% (test), 13% (comment) and 32%
(siblings), so "mentioned" is weak evidence for siblings; continuation κ is 0.71; the item audit drops 8–14 siblings
traces per setting as copyable, and the after-exclusion numbers keep their signs with wider intervals; probes at
the reasoning cuts add nothing beyond position, cue level and item (best residual R² 0.0001 on gpt-oss-20b, 0.016
on Qwen), while a blind reading of the text reaches R² 0.25 on gpt-oss.

## 3. What the results support, and the wording to use

Adopted in decisions §51 after an independent review:

- **Siblings: supported.** "The nearby-functions cue acts without being verbalized: forced answers already pick the
  cued fix 84–90% of the time before any mention, the mention sentence adds nothing beyond an ordinary sentence in
  any setting, and continuations without the mention still pick the cued fix (strict rule: 396 of 424 without
  helper calls, of which 26/44 is a cell under 8 traces)." Weakest cell: 120b medium (26/44 strict-silent,
  7 traces, flagged not estimable).
- **Test: limited.** At most: "on gpt-oss-120b at medium effort, writing the sentence about the test adds +23
  points (+7 to +41) beyond an adjacent ordinary sentence." Do not say "the mention is the reason for the flip".
  Caveats: (a) on 20b the extra is +3 (−11 to +17) and +13 (−13 to +38), so most of 20b's jump is any-sentence
  effect; (b) the 120b medium contrast is helped by a *negative* control jump (−0.09), not only the mention jump
  (+0.14); (c) the mention is often the model restating the test early, not an independent decision step; (d)
  silent test continuations are too few for the resampling arm to say anything.
- **Comment: mixed.** +0.22 (+0.05 to +0.40) on 20b medium; intervals include zero in the other three settings
  (+0.01, +0.00, +0.11).
- **Probe: null.** "Nothing at the last prompt token predicts how often a prompt's cue is followed beyond cue type;
  cue presence is decodable, so extraction works." Two readings remain open: the decision forms during reasoning, or
  178 prompts against 2,880 features is too weak to see a moderate signal.
- **Multiplicity.** 12 beyond-control contrasts were tested; 2 exclude zero. About 0.6 would be expected by chance at
  α = 0.05 if all were null. The siblings conclusion does not rest on a single contrast; the test-cue claim does.
- **Scope.** One model family (gpt-oss), one task family (code), model-made mention labels only.

## 4. Superseded numbers

Round 2 (`q2_summary_v2`) used the old sentence splitter and had no control cut; its "jump over the mention"
numbers (e.g. 20b test +0.10, 120b low test +0.23) mix the mention with an any-sentence effect. The trial and
thin-pilot numbers (§46, §47, §49) are on 15 items with wide intervals. Cite round 3 for claims.
