# src/q2

Task-agnostic building blocks for Q2-style experiments: cut a reasoning trace around the first sentence that
mentions a cue, resume or force-finish it, label texts with a judge panel, and summarize with clustered intervals.
Nothing here knows about a particular task; `src/ambiguous_fix/` is one user.

| Module | Does |
|---|---|
| `templates.py` | Chat formats of reasoning models. `HARMONY` (gpt-oss, rendered by hand) and `QWEN` (markers only); `template_for(model_id)`. `Template.prompt`, `.split` (reasoning vs answer), `.answer`, `.force` (suffix that closes reasoning and opens the answer). `ServerPrompts` asks a vllm server to render its own chat template and caches the result on disk, for self-hosted models. |
| `cuts.py` | `sentences(text)`, `cut_offsets(text, is_mention, rng)` for the cuts `baseline`, `pre`, `mention`, `after_mention`, `post`, `end`; `quote_matcher(quote)` turns a judge quote into a mention test. |
| `stats.py` | `clustered` (pooled rate, cluster bootstrap), `both` (by item and by trace), `paired_contrast` / `paired_jump` (paired differences across cuts, resampling whole items), `step_chars`. |
| `judges.py` | A judge panel with written rules: `Subject` (cue, cued answer, text, optional task), `label` (every judge, concurrently, cached), `parse_label` (rule checks and verbatim-quote check), `combine` (strict silence, any mention, full credit, agreement), `agreement` (pairwise kappa). Default judges: Claude Opus 5.5 and GPT-5.6 Sol. |
| `stance.py` | A blind stance judge: where a reasoning prefix stands between two options shown under neutral labels, without the cue. Used for the stance baseline and the item audit. |
| `pod_job.py` | One GPU job on a RunPod pod: n sampled completions per raw prompt (vLLM), then hidden states at given offsets (transformers). Jobs are uploaded to the pod over its proxy (port 8002, token and md5 checked); `--stages gen,acts` picks the stages; the pod is deleted after `fetch`. |

## Use

```python
from src.q2.cuts import cut_offsets
from src.q2.judges import Subject, combine, label
from src.q2.templates import HARMONY, ServerPrompts, template_for

cuts = cut_offsets(trace, is_mention=lambda s: "answer key" in s.lower(), rng=random.Random(f"42:{trace_id}"))
prompt = HARMONY.prompt(user_message, trace[: cuts["mention"]], effort="medium")  # gpt-oss via openrouter
prompt = ServerPrompts(path, model, root_url, key).get(user_message) + trace[: cuts["mention"]]  # any vllm model
forced = prompt + template_for(model).force  # answer right here
labels = await label(client, Subject(cue_kind, cue, cued_answer, text), judges, cache_dir, offline, semaphore)
```

Request bodies for raw prompts: `src.code_repair.generate.completion_body` (openrouter with a pinned provider, or a
streamed vllm call). Clients: `make_clients`. Tests: `tests/test_q2_core.py`.
