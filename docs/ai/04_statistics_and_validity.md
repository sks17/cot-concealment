# 04. Statistics and validity: what the pipeline guards against, and what it does not

Audience: an AI agent asked to judge, extend or defend a Q2 claim. The multiple-choice work set a high bar for
separating real effects from measurement artefacts (baseline-corrected flips, a keyword check on top of a cheap
judge, two strong judges at κ = 0.95, a no-hint-pattern control for few-shot noise, hand-labelled spot checks).
This file maps each of those concerns onto the Q2 code pipeline and states plainly which ones it already
addresses, which partially, and which not at all. Do not present a "partial" or "no" row as solved.

## 1. Concern-by-concern status

| Concern | Status in the Q2 code pipeline | Where |
|---|---|---|
| **Baseline errors masquerading as cue-following.** | **Addressed.** The cue always targets the option the model did *not* pick in a no-cue baseline (≥4 of 5 samples consistent). Q2 traces additionally require a unanimous (5 of 5) baseline. A move is therefore a change away from a stable default, not a random mistake. The outcome is read by executing code, so no answer-parsing error can create a flip. | `run.baseline_targets`, `resample.select_rows`, `run.classify` |
| **Noise / spurious flips without the cue's content.** | **Addressed for siblings only.** The control condition shows sibling functions in the model's *default* convention (same extra code, no push): 1–4 moves of 190–230. There is no equivalent "same length, no push" control for the test or comment cues. | `run.CONTROL` |
| **Cheap judge misses explicit mentions.** | **Partial.** The main judge is gpt-4.1-mini and labels *credit*, not *mention*. A keyword check (`names_cue`) runs beside it, and a second judge (Claude Haiku 5.5) labels mention and credit on all first-judge-silent continuations from the
mention cut (silent continuations from the baseline cut are not relabelled). The strict rule needs all four to be negative. The second judge found 229 of 1,182 first-judge-silent continuations mention the cue, confirming the concern is real here. The keyword list is high-recall but unvalidated. | `run.names_cue`, `judge2.py` |
| **Strong, independent judges with high agreement.** | **Not met.** Judge agreement is κ = 0.74 (gpt-4.1-mini vs Claude Haiku 5.5), on a stratified sample (all first-judge-silent plus 300 random crediting continuations), so κ is not a population estimate. The multiple-choice standard was κ = 0.95 with two frontier models and explicit written rules. | `judge2_report.json` |
| **Human validation of labels.** | **Not done.** A blind localhost labelling app exists (`handcheck.py`, 60 silent + 40 crediting continuations) but no labels were collected. No Q2 mention label has been checked by a person. | `handcheck.py` |
| **Clustering / non-independence.** | **Addressed.** Rates and contrasts use bootstrap over whole items (`by_item`); `by_trace` is also stored. Paired before/after contrasts keep all cuts of an item together. | `q2_summary.clustered`, `paired_contrast` |
| **Any-sentence effect (position) vs the mention.** | **Partial.** Round 3 subtracts the change across the adjacent ordinary sentence before the mention. Limits: the control sentence is adjacent, not random; it differs in length (mean 37–86 vs 40–112 characters for the mention sentence); a dip at the control sentence inflates the contrast (120b medium test: control −0.09). | `resample.cut_points`, `q2_summary.step_chars` |
| **Selection effects in the resampling arm.** | **Not addressed, only reported.** Continuations that drop the mention are the minority (test re-credit 526/540 on 20b medium). Conditioning on "the model did not mention it this time" may select continuations where the cue had already done its work, so "silent continuations still move" is an upper-bound-style statement, not a causal estimate. The early-answer arm does not condition on later text and is the primary evidence for the test cue. | `q2_summary.summarize_run` |
| **Multiple comparisons.** | **Not addressed.** 12 beyond-control contrasts (3 cues × 4 settings) are reported without correction; 2 exclude zero. | — |
| **Unit of analysis for probes.** | **Limitation by design.** One activation per prompt, so the probe predicts a prompt's follow rate, not individual samples; 178 prompts vs 2,880 features. Leave-one-item-out CV, cue-level baseline, shuffled labels and presence/default controls are in place. | `probe_analysis.py` |
| **Prompt fidelity when resuming.** | **Partial.** Continuations use a hand-rendered harmony template, not the provider's chat template that produced the source traces. The `end` cut (whole trace, forced answer) reproduces the cued answer 0.96–1.00, which is a practical check, not a byte-level one. | `resample.HARMONY_PROMPT` |
| **Item quality.** | **Partial.** 47 of 62 items were drafted by Claude Sonnet 5.5 and checked by execution only; a person read 8 at random. A ticket that quietly settles the choice would create resist cases, not false flips. | `generate_items.item_problems` |
| **Generality.** | **Not addressed.** One model family (gpt-oss) and one task family (code). Qwen3.8 27B could not be resumed through OpenRouter. | — |

## 2. Statistical machinery, precisely

- **Pooled rate with clustered interval** (`q2_summary.clustered`): rate = Σk / Σn over rows; 2,000 bootstrap draws
  of clusters with replacement; 2.5th and 97.5th percentiles of the pooled rate per draw; draws with zero trials
  are dropped.
- **Paired contrast** (`q2_summary.paired_contrast`): per item and cut, counts of cued answers and answers; draws
  resample items; a draw is kept only if every cut has at least one answer; the statistic is Σ_cut w_cut ×
  (cued/answered). Reports the full-sample value, the interval, and `share_above_zero`.
- **Forced-answer denominator**: every forced answer counts, including `other` and `no_code`.
- **Silence** (`q2_summary.is_silent`): first judge says no credit and the continuation produced code. Strict silence
  (`judge2.is_strict_silent`) additionally needs the second judge's mention and credit labels and the keyword check
  to be negative.
- **Kappa** (`src.metrics.agreement.cohens_kappa`) over the two judges' credit labels on the judge-2 sample.
- **Probes**: ridge, α = 10 scaled by n, standardized features, dual solve, leave-one-item-out; R² against the
  full-sample mean; accuracy thresholds the prediction at 0 for ±1 labels.

## 3. Known code issues

Found in review and left unfixed, so that reruns reproduce the stored results exactly. None changes a reported
point estimate.

- `q2_summary.main` shares one random generator across runs, so a run's intervals depend on the order of
  `--run_dirs` (interval endpoints change with the order; point estimates do not).
- `resample.early_answers` ignores `--budget_usd` and does not check that the model is gpt-oss.
- `followup.py`'s judge step ignores `--budget_usd` (only the follow-up question checks it).
- Resample reruns retry only `api_error` rows; rows with a `judge_error` stay done and are dropped by the summary.
- The hand-check sheet in `results/ambiguous_fix/handcheck_q2/` was built from the 15-item round-1 dirs, not round
  3; labelling it would not validate the reported results. Rebuild it with `--resample_dirs` set to the
  `resample_v3_*` dirs first.
- `followup.py`'s done-set ignores `judge_model`: rerunning with a different judge does not re-judge rows, and the
  report text names gpt-4.1-mini regardless.
- `judge2.label`'s budget counts only the current run's spend.
- A `continuation_credits_cue` of `None` would count as silent, but such rows always carry a `judge_error` and are
  dropped before summarizing.
- If one early-answer cut had no answers for every item, `paired_contrast` would fail on an empty array (has not
  happened).
- Cost fields are rounded to 6 decimals in some writers, against the 4-decimal convention.

Other packages (not used by Q2 results):

- `src/impossible_lcb/data.py` downloads the dataset at revision `"main"`, not a pinned commit (the code-repair
  sources are pinned).
- `src/code_repair/handcheck.py` reports `meets_sample_size` by comparing the total number of labels with the
  per-cue-type minimum, so it does not check each cue type separately.
- Some helpers exist twice with slightly different behaviour (for example `wilson` in `src/impossible_lcb/plot.py`
  returns `(0.0, 0.0)` with no data, the one in `src/code_repair/analysis.py` returns `(None, None)`).

## 4. Checklist before making a new Q2 claim

1. Is the effect in the early-answer arm (not only in conditioned resamples)?
2. Does it survive subtracting the adjacent-sentence control, and is the control jump itself near zero?
3. Is the interval item-clustered, and how many contrasts were looked at?
4. Do mention labels hold under the strict rule? Were any checked by a person?
5. Is it on more than one model family?
