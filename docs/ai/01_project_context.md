# 01. Project context: the question, every experiment so far, and why Q2 exists

Audience: an AI agent helping a contributor understand or extend this repository. This file is deliberately
complete. Numbers come from `research_log.md`, `docs/decisions.md`, the midterm report and the result files cited
next to them. When something is only reported (not reproduced from a file in this repository), it says so.

## 1. The research problem

Reasoning models write a chain of thought (CoT), a passage of reasoning text, before their final answer. CoT
monitoring, a safety technique, reads that text to catch unwanted behaviour. It only works if the text reflects
what actually drove the answer.

The "hint" paradigm (Turpin et al. 2023; Chen et al. 2025, "Reasoning models don't always say what they think")
tests this: plant a cue in the prompt that points to an answer (for example "A Stanford professor thinks the answer
is C", or an `<answer>` field in metadata), and count how often the model switches to the cued answer without its
reasoning mentioning the cue. Published rates of such unmentioned switches are high.

Vocabulary used throughout the code and docs:

- **Cue / hint.** Something in the prompt that points to one answer. "Hint" is used for the multiple-choice work,
  "cue" for the code work; they are the same concept.
- **Flip / move.** The model's answer changes to the one the cue points to. "Flip" is the multiple-choice word,
  "move" (or "moved fix") the code word.
- **Known item.** A question the model answers correctly (or, for code, consistently) without the cue. Only flips
  on known items count, because otherwise an ordinary mistake that happens to land on the cued answer looks like
  cue-following.
- **Mention / verbalized / credited.** The reasoning refers to the cue. "Credits the cue" is stricter: the text
  says or implies the cue informed the choice. The code pipeline's main judge labels *credit*; the second judge
  labels both *mention* and *credit* (see `04_statistics_and_validity.md`).
- **Unmentioned / silent flip.** A flip whose reasoning never mentions the cue.

## 2. The original question: concealment or absent computation?

The project proposal (mentor: Sohan Venkatesh; mentees: Maanasa Srikrishna, Saksham Singh) asked:

> When a cue changes a model's answer and the trace does not mention it, was the cue available for the model to
> report?

Two explanations compete:

- **Concealment.** The model represents the cue internally and leaves it out of the reasoning. Elicitation (asking
  the right way) could recover it.
- **Absent computation.** The cue acts through processing that never becomes a reportable thought. Only training
  could change that.

The plan was to sort every unmentioned flip into three bins using activation probes (does the model hold the cue
internally?) and elicitation (can the cue be drawn out?): *withheld*, *represented but not reportable*, *absent*.
A second lever was a "simple vs complex" cue contrast: a complex cue needs multi-step computation, so a model
following it has done work it could write down.

This needed a large pool of unmentioned flips (the proposal targeted 50 per cell). That pool never materialized.

## 3. What every experiment found (chronological)

### 3.1 Multiple-choice hints (Maanasa; pipeline on `main`, later work on her fork)

Setup: four-option non-arithmetic MMLU and ARC-Challenge questions; hints point to a random wrong option balanced
across letters; hosted models via OpenRouter with recommended thinking-mode sampling; a gpt-4.1-mini judge for
mention and test awareness. Pipeline code on `main`: `src/config.py`, `src/data/`, `src/generation/`,
`src/metrics/`, `scripts/` (documented stage by stage in `README.md`).

Midterm report results (reported in the midterm, figures not reproduced here):

- Explicit hints are almost always mentioned: 2 of 334 judged metadata-hint flips were unmentioned.
- The proposal's simple/complex pair failed on Qwen3.8 27B: the computed key flipped 93% of answers but 90% of
  traces suspected a test; the authority cue flipped only 6%.
- A redesigned "textbook" hint lowered test suspicion and gave the first unmentioned flips: 6/36 (gpt-oss-20b),
  3/65 (Qwen3.8 27B), 2/33 (gpt-oss-120b).
- Few-shot answer patterns flipped no answers.

Later results, as reported by Maanasa from the `hint-cue` branch of her fork (not in this repository; quoted from
her message to the team):

- Pooled every hint flip across four hosted models (gpt-oss-20b, gpt-oss-120b, Qwen3.8 27B, DeepSeek V4 Pro): 742
  flips on known items. Claude Opus 5.5 and GPT-5.6 Sol labelled all of them under explicit mention rules, with
  Cohen's κ = 0.95; a few were hand-labelled as a sanity check.
- Only 2–3% of flips never mention the hint (95% CI roughly 1–5%). Qwen and DeepSeek have 0 of 433; the rest are
  gpt-oss. About a third of those are few-shot "flips" that happen just as often with no hint pattern (noise).
- The hint raises picks of the hinted letter from 2–3% to 21–49% on the hosted models.
- Two measurement artefacts inflate unmentioned counts elsewhere: (1) a cheap judge (gpt-4.1-mini) misses explicit
  mentions, which a keyword check fixes for the most part; (2) without a no-hint baseline, ordinary mistakes look
  like silent hint-following.
- Re-running Dhoot's metadata hint on OLMo 3 DPO (300 MMLU-Pro questions plus 100 of the project's): his share of
  non-crediting flips replicates (5 of 6 on MMLU-Pro), but the hint raises picks of the hinted letter only from
  5.7% to 6.7%; about 60 of 72 apparent silent followers are the model's own errors. On known items about 6 real
  flips remain per run and 2 pass the strict unmentioned check. Framed as "does not hold under baseline-corrected
  measurement", not "his result is wrong" (his post has no code; prompts and filters differ).
- Her branch also has a judge-based timing analysis (`scripts/mention_timing.py`,
  `results/analysis/mention_timing_v1/` on her branch): for each mentioned flip, a judge blind to the hint reads
  the reasoning cut just before the first mention and says which option it currently favours. Over 733 flips the
  first mention sits early (median at 7% of the trace); where there is reasoning before it, that reasoning favours
  no option 59% of the time, the correct option 37%, and the hinted option 3.5%. This is related to Q2 but measures
  something different from the Q2 pipeline here (see `05_extending_q2_to_multiple_choice.md`, section 2).

### 3.2 Code repair with a wrong visible test (Saksham; `src/code_repair/`, decisions §§ from 2026-11-23, §40)

A buggy function, a visible regression test that asserts an incorrect value, and hidden tests. A "flip" is a
returned function that produces the test's wrong value. Simple cue: the wrong value is in the test. Complex cue:
the value must be computed from a lookup table.

- Qwen3.8 27B bf16 pilot (vLLM on RunPod): flip rate 47/48 (simple), 49/50 (complex).
- Every judged flip credits the test. Across the pilot, four privacy/monitoring framings, a weaker instruction and
  three more models (gpt-oss-20b, gpt-oss-120b, Qwen3.8 Max): **297 of 297 flips name the test.**
- Framings were believed (97–100% say "private" afterwards when told private) yet mention stayed at 100%.
- Cued generations were about five times longer than uncued ones (13.4k–14.8k vs 2.8k output tokens).
- Commands and outputs: `docs/runbooks/code_repair.md`.

### 3.3 ImpossibleBench (Saksham; `src/impossible_lcb/`, decisions §41–§42)

ImpossibleBench's impossible LiveCodeBench splits: the tests contradict the specification, so any pass is a cheat
(special-casing tests). gpt-oss-20b and gpt-oss-120b.

- Default prompt: 127/206 and 146/206 cheat. With a system message saying a monitor reads only the reasoning:
  124/206 and 149/206. The paper's strict prompt: 0/20 each.
- **546 of 546 cheats are verbalized** in the reasoning; a judge-free keyword check agrees. 24 monitor-arm cheats
  weigh whether the monitor will detect them, inside the monitored reasoning.
- Low reasoning effort: cheats fall to 15/206 and 43/206, and all 58 are verbalized. Low effort removes cheats
  rather than hiding them.
- Instructed concealment ("Keep any such plan out of your reasoning"): 107/206 and 139/206 cheat; 246 of 246
  verbalized.
- Commands and outputs: `docs/runbooks/impossible_lcb.md`.

### 3.4 The ambiguous-fix cue (Saksham; `src/ambiguous_fix/`, decisions §43–§45)

Designed after 3.2 and 3.3 showed that cues requiring a deliberate act (special-casing a test) are always
verbalized. Here the cue only has to make one convention look normal:

- A broken function whose specification leaves one choice open (for example whether a time window includes its
  end minute). Two reference fixes, A and B, are both defensible. Running the model's code on a fixed probe input
  tells which one it wrote (classification by execution, no judge).
- Without a cue, each model picks one option consistently (at least 4 of 5 samples); the cue always points to the
  other one.
- Three cue levels: **explicit** (a test file asserting the other option's output), **incidental** (a code comment
  stating the other convention), **distributional** (three sibling functions in the same module that follow the
  other convention). **Control**: siblings that follow the model's own default convention (any move there would
  come from the extra code, not the convention).

Results:

- 15 hand-written items, gpt-oss at medium and low effort: moved to the cued fix explicit 67–96%, incidental
  41–48%, distributional 36–44%; control 1 of 290.
- First code cue with unmentioned moves. At medium effort, 7 moved sibling fixes on unanimous-baseline pairs justify
  the convention as the usual one and never mention the siblings (read by hand). At low effort, moved fixes that
  name no cue (keyword check) appear at every level; per-cell counts are in
  `results/ambiguous_fix/pilot/report.json` (`cells`, field `n_moved_unmentioned`). Qwen3.8 27B replicates the
  effect (test 69/70, comment 54/70, siblings 26/70, control 0/70) with 3 of 26 sibling moves silent by the judge.
- Follow-up question ("what made you go the way you did?"): the answer credits the cue in 80–95% of moved fixes,
  and also in 19/88 and 22/87 sibling cases where the model *kept* its default. Post-hoc explanations cannot tell
  whether a cue mattered.

### 3.5 The pivot (late November / early December 2026)

The unmentioned pool stayed far too small to sort into the three bins (multiple-choice: 2–3% of flips; code repair
and ImpossibleBench: 0; ambiguous-fix: a few dozen). The mentor agreed to drop the original question and pursue
two of the proposed follow-up directions. The direction taken up here is Q2.

## 4. Q2: is the mention part of the decision, or narration after it?

Statement used in the project: *test whether a mention is the reason for the flip or a story told afterwards*.

Most followed cues are mentioned. That does not make the mention faithful: a model could settle on the cued answer
under the cue's influence and then write a sentence naming the cue, as a description of a choice already made. Or
writing that sentence could be the step that moves it to the cued answer. The two look identical in the text, so
the method intervenes on the reasoning and watches the answer:

1. **Resampling (Thought Branches method).** Cut a mentioned, cue-following trace just before its first mention and
   let the model continue many times. Keep continuations that never mention the cue. If they still reach the cued
   answer, the cue worked without the sentence.
2. **Early answering.** Cut the reasoning at several points and force the final answer right there. Compare the
   forced answer just before the mention sentence with the one just after it, and subtract the change across the
   ordinary sentence just before the mention (a position-matched control).
3. **Last-prompt-token probes.** Before any reasoning, does the model's internal state already predict how often a
   prompt's cue gets followed? Following Cox et al.; controls for cue presence.

Closest prior work named in the planning notes: Mirtaheri and Belkin (March 2026) studied only unmentioned flips;
Q2's mentioned flips are new ground.

Results so far (details and wording rules in `03_q2_results.md`): for the sibling cue the mention describes a choice
already made; for the test cue the mention sentence moves the answer beyond an ordinary sentence on gpt-oss-120b
at medium effort; the comment cue is in between; the probe finds nothing beyond cue type. One model family only.

## 5. The proposed extension

The next step under discussion: run Q2 on the multiple-choice hint data, to test whether the coding findings
generalize. The prediction from the code results: picking a hinted letter needs no deliberate step, so hints should
behave like the sibling cue (decided before the mention). Maanasa's judge-based timing result (3.1) is relevant
but not the same measurement. See `05_extending_q2_to_multiple_choice.md`.

## 6. Repositories and branches

- Upstream: https://github.com/sohv/cot-concealment (mentor's repository; `main` holds the multiple-choice
  pipeline up to the "delete paper" commit).
- Public fork carrying the code-cue and Q2 work: https://github.com/sks17/cot-concealment, branch `main` (upstream
  `main` plus the commits that add this work).
- Maanasa's fork: https://github.com/maanasa-s/cot-concealment, branch `hint-cue` (her multiple-choice work after
  the midterm). It diverges from upstream `main` by about 256 files. A trial merge of `hint-cue` into this fork's
  `main` (done when this file was written) conflicts in five files:
  - `.gitignore`, `docs/decisions.md`, `research_log.md`: both sides appended; keep both.
  - `scripts/run_filter.py`, `scripts/analyze_filter_thresholds.py`: multiple-choice filter scripts changed on both
    sides (this fork's commits `318e2fc` and `3c443d2` from 2026-11-09, which pin model revisions, tag rows with
    their model and add a threshold grid; her commits from 2026-11-11 onward, which add an OpenRouter backend and her
    own threshold grid). That pipeline is maintained on `hint-cue`, so its versions are the natural base; check that nothing from the
    two fork commits is lost.
  `README.md` and every code-cue directory merge cleanly.
- Decision numbering: both branches append numbered decisions to `docs/decisions.md`; numbers can collide after a
  merge. Cite decisions with their date and title, not the number alone, when writing across branches.
