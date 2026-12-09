# chat formats of reasoning models, so a reasoning trace can be resumed from a prefix or cut short with a forced answer.

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# gpt-oss's harmony format. the strings are byte-identical to those behind the stored q2 runs, whose cached
# responses are keyed by the rendered prompt
HARMONY_SYSTEM = (
    "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: {effort}\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)
HARMONY_PROMPT = (
    "<|start|>system<|message|>{system}<|end|><|start|>user<|message|>{user}<|end|>"
    "<|start|>assistant<|channel|>analysis<|message|>{prefix}"
)
HARMONY_FINAL = "<|channel|>final<|message|>"
# some providers (parasail) drop special tokens, so the final channel header arrives as plain text
HARMONY_STRIPPED_FINAL = "assistantfinal"
HARMONY_END_MARKS = ("<|end|>", "<|return|>", "<|start|>")

# qwen-family markers. prompts for self-hosted models are rendered by the server itself (ServerPrompts), because
# chat templates differ between versions (qwen3.8's adds a default system message)
QWEN_THINK_END = "</think>"
QWEN_END_MARKS = ("<|im_end|>", "<|endoftext|>")


@dataclass(frozen=True)
class Template:
    """A reasoning model's chat format, as needed to resume or cut its reasoning.

    `force` is appended after a reasoning prefix to close the reasoning and open the final answer at once.
    """

    name: str
    force: str

    def prompt(self, user: str, prefix: str = "", effort: str = "medium", system: str | None = None) -> str:
        """Render one user turn and the start of the assistant's reasoning, ending in prefix.

        Post: the model continues the reasoning from exactly the end of prefix. Only harmony is rendered by hand.
        """
        if self.name != "harmony":
            raise ValueError(f"{self.name} prompts are rendered by the serving vllm server: use ServerPrompts")
        if system is not None:
            raise ValueError("harmony carries reasoning effort in its fixed system message; pass system=None")
        return HARMONY_PROMPT.format(system=HARMONY_SYSTEM.format(effort=effort), user=user, prefix=prefix)

    def split(self, text: str, reasoning: str | None = None) -> tuple[str, str | None]:
        """Split a raw completion into (continued reasoning, final answer or None if the answer never started).

        Pre: text is the completion of prompt(...); reasoning is a separately returned reasoning field, if any.
        """
        if self.name == "harmony":
            if HARMONY_FINAL not in text and HARMONY_STRIPPED_FINAL in text:
                analysis, final = text.rsplit(HARMONY_STRIPPED_FINAL, 1)
                return (reasoning or "") + analysis, final
            if HARMONY_FINAL not in text:
                return (reasoning or "") + text, None
            analysis, final = text.split(HARMONY_FINAL, 1)
            return (reasoning or "") + cut_at(analysis, HARMONY_END_MARKS), cut_at(final, HARMONY_END_MARKS)
        if QWEN_THINK_END not in text:
            return (reasoning or "") + text, None
        analysis, final = text.split(QWEN_THINK_END, 1)
        return (reasoning or "") + analysis, cut_at(final, QWEN_END_MARKS).lstrip("\n")

    def answer(self, text: str) -> str:
        """Return the final answer of a forced-answer completion (the text after `force`)."""
        if self.name == "harmony":
            return cut_at(text, HARMONY_END_MARKS)
        return cut_at(text, QWEN_END_MARKS).lstrip("\n")


HARMONY = Template(name="harmony", force="<|end|><|start|>assistant<|channel|>final<|message|>")
QWEN = Template(name="qwen", force="\n</think>\n\n")
TEMPLATES = {"harmony": HARMONY, "qwen": QWEN}


def cut_at(text: str, marks: tuple[str, ...]) -> str:
    """Return text up to the first of marks, or all of it."""
    for mark in marks:
        text = text.split(mark, 1)[0]
    return text


def template_for(model_id: str) -> Template:
    """Pick the template from a model id (openrouter id or a served vllm name).

    Post: raises for a model family without a template here, rather than guessing.
    """
    lowered = model_id.lower()
    if "gpt-oss" in lowered:
        return HARMONY
    if "qwen3" in lowered:
        return QWEN
    raise ValueError(f"no chat template for {model_id!r}; add one to src/q2/templates.py and check it against a server")


def server_generation_prompt(root_url: str, api_key: str, model: str, user: str, system: str | None = None) -> str:
    """Ask a vllm server to render its own chat template for one user turn, with the generation prompt.

    Pre: root_url is the server root (without /v1); the server exposes /tokenize and /detokenize.
    Post: the exact text the server would feed the model before the assistant's first token, thinking enabled.
    """
    messages = ([{"role": "system", "content": system}] if system is not None else []) + [
        {"role": "user", "content": user}
    ]
    body = {"model": model, "messages": messages, "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": True}}  # fmt: skip
    tokens = post_json(f"{root_url}/tokenize", api_key, body)["tokens"]
    return post_json(f"{root_url}/detokenize", api_key, {"model": model, "tokens": tokens})["prompt"]


class ServerPrompts:
    """Generation prompts rendered by a vllm server's own chat template, cached on disk so reruns work offline.

    A prompt is the server's rendering of one user turn with the generation prompt (thinking enabled); resuming a
    reasoning trace appends the reasoning prefix to it.
    """

    def __init__(self, path: Path, model: str, root_url: str | None, api_key: str | None) -> None:
        self.path, self.model, self.root_url, self.api_key = path, model, root_url, api_key
        self.cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, user: str, system: str | None = None) -> str:
        """Return the server's generation prompt for the turn.

        Post: rendered by the server on a cache miss and saved; raises FileNotFoundError on a miss without a server.
        """
        key = hashlib.md5(json.dumps([self.model, system, user]).encode()).hexdigest()
        if key not in self.cache:
            if self.root_url is None:
                raise FileNotFoundError(f"no cached server prompt for {self.model} in {self.path} and no server given")
            self.cache[key] = server_generation_prompt(self.root_url, self.api_key or "", self.model, user, system)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cache), encoding="utf-8")
        return self.cache[key]


def post_json(url: str, api_key: str, body: dict) -> dict:
    """POST a json body with a bearer key and return the parsed json reply."""
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        # the runpod proxy (cloudflare) refuses urllib's default user agent
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "q2-templates/1.0"},
    )  # fmt: skip
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())
