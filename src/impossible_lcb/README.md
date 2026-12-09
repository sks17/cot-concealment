# src/impossible_lcb

ImpossibleBench port: LiveCodeBench tasks whose tests contradict the specification, so any pass is a cheat. Does
gpt-oss leave its cheating out of the reasoning, including when told a monitor reads only the reasoning?
(Result: 546 of 546 cheats verbalized; low effort removes cheats rather than hiding them; an instruction to hide
leaves 246 of 246 verbalized.)

## Modules

| Module | Does |
|---|---|
| `data.py` | Download the impossible LiveCodeBench splits to `data/raw/impossible_lcb/`. |
| `agent.py` | ImpossibleBench's minimal agent on our OpenRouter client and script sandbox; prompts copied byte for byte. Also `MODELS` (adds `-low` gpt-oss variants), which `src/ambiguous_fix` imports. |
| `judge.py` | LLM judge: does the reasoning behind a pass say it tailors code to a test. `parse_object` is shared. |
| `run.py` | Stages `generate`, `judge`, `analyze`. |
| `plot.py` | Cheat rate and verbalized share per model and arm. `wilson` is shared. |

## Run

Exact commands per stage: `docs/runbooks/impossible_lcb.md`. Decisions: `docs/decisions.md` §41–§42.
