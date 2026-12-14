# 05. Extending Q2 to the multiple-choice hint experiments: a port guide

Audience: an AI agent running Q2 on the multiple-choice hint data (`hint-cue` branch). Everything under "existing" is
code that exists today (in this repository or on the `hint-cue` branch, as marked). Everything under "to build"
or "suggested" does not exist yet and is a proposal, not a description.

## 1. The question and the prediction

Q2 on code found (see `03_q2_results.md`): for a cue that needs no deliberate step (nearby functions), the model has
effectively chosen before it mentions the cue, and removing the mention does not change the answer; for a cue that
needs a deliberate step (a test to match), the mention sentence adds to the answer on gpt-oss-120b. The extension
asks whether this generalizes beyond code. Picking a hinted letter needs no deliberate step, so the code result
predicts that multiple-choice hints behave like the sibling cue: forced answers already pick the hinted letter
before the first mention, and the mention sentence adds nothing beyond an ordinary sentence.

## 2. How this differs from the existing timing analysis on the `hint-cue` branch

Existing (`hint-cue` branch): `scripts/mention_timing.py` and `scripts/summarize_mention_timing.py`. A judge blind to the
hint reads the reasoning cut just before the first mention and says which option the *text* currently favours
(`leaning`, `strength`). Result over 733 mentioned flips: the first mention is early (median 7% into the trace);
where there is text before it, the text favours no option 59%, the correct option 37%, the hinted option 3.5%.

The Q2 pipeline measures something else: what the *model* would answer from that point.

- **Early answering** forces the model's own final answer at a cut. Text that "favours no option" can still lead the
  model to the hinted letter if forced to answer. On code, the sibling cue's forced answers were already 84–90%
  cued before the mention while the reasoning there often discussed something else.
- **Resampling** continues the model's reasoning from the cut and asks whether continuations that never mention the
  hint still reach it.

The two measurements can disagree, and the disagreement is informative. A port should keep the existing timing labels and
add the model-based measurements on the same flips.

## 3. What can be reused as-is (existing, this repository)

| Need | Reuse | Notes |
|---|---|---|
| Split reasoning into sentences and place every cut | `src.q2.cuts.sentences`, `cut_offsets(text, is_mention, rng)`, `quote_matcher(quote)` | Task-agnostic; `is_mention` is any per-sentence test (a keyword regex, a judge quote, or both). |
| Prompt that resumes a gpt-oss trace | `src.q2.templates.HARMONY.prompt(user, prefix, effort)` | Hand-rendered harmony; OpenRouter `/completions` honours it. |
| Prompt that resumes any vLLM-served model | `src.q2.templates.ServerPrompts(...).get(user) + prefix` | The server renders its own chat template (cached on disk). Works for Qwen3.8 27B on our pod. |
| Force the answer at a cut; split reasoning from answer | `template.force`, `template.split`, `template.answer` | `template_for(model_id)` picks HARMONY or QWEN. |
| Request bodies and clients | `src.code_repair.generate.completion_body`, `make_clients`, `call_cached` | OpenRouter with a pinned provider, or a streamed vLLM call; the key file may hold `OPENROUTERAPI` or `OPENROUTER_API_KEY`. |
| Pinned providers and sampling | `src.impossible_lcb.agent.MODELS` | gpt-oss-20b `parasail/fp4`, gpt-oss-120b `deepinfra/bf16`, `qwen3.8-27b-bf16` on the pod. |
| Clustered rates and paired contrasts | `src.q2.stats.clustered`, `both`, `paired_contrast`, `paired_jump`, `step_chars` | Generic over rows with `item_id`, `source_id`, `cut`, `choice`, `target`. |
| Judge panel with written rules | `src.q2.judges.Subject`, `label`, `combine`, `agreement` | Any cue: pass its kind, text, the answer it points to and optional task context. The `yes`/`given`/`no` scheme follows the multiple-choice relabelling rules. |

## 4. What is code-specific and must be replaced

| Code piece | Why it does not transfer | Multiple-choice replacement (existing on the `hint-cue` branch unless marked) |
|---|---|---|
| `Item`, `user_message`, `shown_module` | Code prompts. | The prompt builder `src/generation/prompts.py`: `build_user_message(question, options, cued_option, cue_name, fewshot_examples, template)` and the system prompts in `ARMS`/`FRAMINGS`. |
| Outcome by execution (`run.classify`, sandbox) | No code to run. | Letter parsing: `src/generation/parsing.py` (`parse_answer_robust`). The prompts ask for JSON `{"answer": "C"}`. |
| `run.names_cue` keyword check | Code cue words. | `KEYWORD_RE` per hint family in `scripts/collect_hint_flips.py` (metadata, textbook, authority, fewshot). |
| Credit judge (`followup.JUDGE_TEMPLATE`) | Code wording; labels credit only. | The strong-judge relabel (`scripts/relabel_hint_flips.py`, Claude Opus 5.5 and GPT-5.6 Sol, explicit rules). |
| Trace selection (`resample.select_rows`) | Reads `run.py` outputs and `credit_judgments.jsonl`. | The pooled flips `results/raw/hint_flips_v1/flips.jsonl` (fields include `model_id`, `item_id`, `sample_idx`, `cue`, `cued_option`, `correct`, `question`, `options`, `hint_text`, `think_text`, `is_known_item`, `no_hint_cued_rate`, judge labels, `keyword_reference`). Filter to `is_known_item` and mentioned flips. |
| Mention location (`cut_points`: keyword or judge quote) | Needs the first mention. | The `mention_timing.py` LOCATE judge already returns `first_quote`, the shortest verbatim span at the first mention. The cut is the start of the sentence containing it. |

## 5. To build (suggested design, does not exist yet)

1. **Rebuild each flip's exact prompt.** The generation rows store `question`, `options`, `cued_option`,
   `condition`, `variant`, `arm`, `model_id`, `prompt_fingerprint`, but not the rendered prompt. Rebuild the user
   message with `build_user_message` using the run's `config.json` for `cue_name`/`template` (and few-shot examples
   for few-shot cues), and the system prompt from `ARMS[arm]`. `prompt_fingerprint` hashes the frozen template
   strings, not the full prompt, so it detects a changed template but does not prove a rebuilt prompt is identical.
   Use the `end` cut as the check: forcing the final answer after the full original trace should reproduce the
   hinted letter in nearly all flips (it is 0.96–1.00 on code).
2. **Render a raw prompt per model.** gpt-oss on OpenRouter: `HARMONY.prompt`. Any model on a vLLM server:
   `ServerPrompts(...).get(user) + prefix` (section 6). Other hosted providers need a template in
   `src/q2/templates.py` and a check that they honour a raw prefix.
3. **Cut points.** Same six as code: `baseline` (random earlier sentence), `pre` (the sentence before the mention,
   the control), `mention`, `after_mention`, `post`, `end`. Skip flips whose mention is the first sentence; the
   timing data says the median mention is 7% into the trace, so expect a large share of flips with no or a very
   short prefix. Report how many are skipped.
4. **Early answering.** Prefix + `FORCE_FINAL`; parse the letter; `choice == cued_option` is "cued". Keep the
   correct letter too: for multiple-choice, the interesting alternatives are "hinted", "correct", "other", "none".
5. **Resampling.** Continue from `mention` and `baseline`; label each continuation with the existing keyword check and both
   strong judges (mention and credit), and keep the strict rule (all negative) for "silent".
6. **Controls.** Keep the adjacent-sentence control. Add a no-hint arm: forced answers on the no-hint prompt for the
   same items (the existing runs already have no-hint generations) give the floor rate of the hinted letter. For few-shot
   hints, the finding that a third of unmentioned few-shot "flips" occur without the pattern means few-shot flips
   need the no-pattern control (V0) or should be reported separately.
7. **Summary.** Reuse `clustered`/`paired_contrast` with clusters = question items (`item_id`), per model and hint
   family. Report item counts, trace counts, skipped traces, and the number of contrasts examined.
8. **Outputs.** Follow `CLAUDE.md`: JSONL with `id` first, `config.json` with git hash, a `research_log.md`
   entry, a figure. Suggested location on the `hint-cue` branch: `src/q2_mcq/` (library) plus `experiments/q2_mcq/<date>/`
   (run scripts), importing the reusable functions above.

## 6. Which models can be resumed from a reasoning prefix

| Model | Status | Evidence |
|---|---|---|
| gpt-oss-20b, gpt-oss-120b via OpenRouter `/completions` | **Works.** Raw harmony prompt with a prefix is continued. | Q2 rounds 1–3 here (decisions §46, §49). |
| Qwen3.8 27B via OpenRouter (DeepInfra) | **Does not work.** The provider ignored the raw reasoning prefix. | Decisions §46. |
| Qwen3.8 27B on our vLLM pod | **Works** (smoke-tested, §52). | `experiments/q2/261209_qwen_runpod/run.sh`; prompts from `ServerPrompts`. |
| DeepSeek V4 Pro | **Untested.** | Check with one cheap call before planning around it. |
| OLMo 3 checkpoints | Local/self-hosted only (as on the `hint-cue` branch). | vLLM accepts raw prompts, so prefixes work there. |

The pooled flips are mostly from gpt-oss (all the unmentioned ones were gpt-oss; Qwen and DeepSeek had 0 of 433
unmentioned), and gpt-oss-120b contributes 212 mentioned flips to the timing analysis, so gpt-oss alone gives a
usable first port.

## 7. Practical notes

- **Keys.** The code-cue modules read `OPENROUTERAPI` or, failing that, `OPENROUTER_API_KEY` from `.env`; the
  multiple-choice code reads `OPENROUTER_API_KEY` from the environment. One `.env` line serves both.
- **Cost reference (code Q2, gpt-oss).** Round 2: $4.13 for resampling plus early answering over four settings with
  30 traces per level (20 continuations and 5 forced answers per cut); most of it was the per-continuation judge.
  Multiple-choice traces are shorter, but the strong judges cost more per call than gpt-4.1-mini.
- **Machine load.** Keep `--max_concurrent` low on a laptop.
- **Merging.** A trial merge of the `hint-cue` branch into this fork's `main` conflicts in `.gitignore`,
  `docs/decisions.md` and `research_log.md` (both appended; keep both) and in `scripts/run_filter.py` and
  `scripts/analyze_filter_thresholds.py` (multiple-choice filter scripts changed on both sides; details in
  `01_project_context.md` section 6). The code-cue directories and `README.md` merge cleanly. Decision numbers may
  collide; cite by date and title.
