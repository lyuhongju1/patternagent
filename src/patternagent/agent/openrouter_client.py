"""A second model family for the agent, through OpenRouter's OpenAI-compatible chat API.

The object returned by make_openrouter_client() offers the one method the agent loop uses,
client.messages.create(...), with the same arguments and a response of the same shape
(content blocks of type text and tool_use, stop_reason, usage, model). The loop, the tools,
the prompts and the held-out check are therefore unchanged; only the model differs.

Messages are kept in the loop's own format and translated on every call:
- tool_result blocks become role "tool" messages, which must follow the assistant turn that
  called them, and any text in the same turn follows as a user message;
- assistant blocks become one assistant message with tool_calls.
The effort setting is passed as OpenRouter's reasoning effort. Prompt-cache settings have no
counterpart and are dropped. The key is read from OPENROUTER_API_KEY and never printed."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import urllib.error
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"
STOP = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens",
        "content_filter": "refusal"}


def _key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    return k


@dataclass
class Block:
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: object = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class Response:
    content: list
    stop_reason: str
    usage: Usage
    model: str
    provider: str | None = None
    stop_details: dict = field(default_factory=dict)


def _get(b, k):
    return b.get(k) if isinstance(b, dict) else getattr(b, k, None)


def to_openai(system: str, messages: list[dict]) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        if m["role"] == "assistant":
            text = "".join(_get(b, "text") or "" for b in blocks if _get(b, "type") == "text")
            calls = [{"id": _get(b, "id"), "type": "function",
                      "function": {"name": _get(b, "name"),
                                   "arguments": json.dumps(_get(b, "input"))
                                   if not isinstance(_get(b, "input"), str) else _get(b, "input")}}
                     for b in blocks if _get(b, "type") == "tool_use"]
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        texts = []
        for b in blocks:
            if _get(b, "type") == "tool_result":
                c = _get(b, "content")
                out.append({"role": "tool", "tool_call_id": _get(b, "tool_use_id"),
                            "content": c if isinstance(c, str) else json.dumps(c)})
            elif _get(b, "type") == "text":
                texts.append(_get(b, "text"))
        if texts:
            out.append({"role": "user", "content": "\n\n".join(texts)})
    return out


def to_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def from_openai(d: dict) -> Response:
    ch = d["choices"][0]
    msg = ch.get("message") or {}
    blocks = []
    if msg.get("content"):
        blocks.append(Block("text", text=msg["content"]))
    for tc in msg.get("tool_calls") or []:
        raw = tc["function"].get("arguments") or "{}"
        try:
            inp = json.loads(raw)
        except json.JSONDecodeError:
            inp = raw  # the loop answers a non-object input with a tool error
        blocks.append(Block("tool_use", id=tc["id"], name=tc["function"]["name"], input=inp))
    stop = STOP.get(ch.get("finish_reason"), ch.get("finish_reason") or "end_turn")
    if blocks and any(b.type == "tool_use" for b in blocks):
        stop = "tool_use"
    u = d.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    usage = Usage(int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                  int(det.get("reasoning_tokens") or 0), float(u.get("cost") or 0.0))
    return Response(blocks, stop, usage, f'{d.get("model", "")}|{d.get("provider")}', d.get("provider"))


class _Messages:
    def __init__(self, parent):
        self.p = parent

    def create(self, *, model, max_tokens, system, tools, messages, output_config=None, **_ignored):
        body = {"model": model, "max_tokens": max_tokens, "messages": to_openai(system, messages),
                "tools": to_tools(tools), "tool_choice": "auto", "usage": {"include": True},
                "provider": {"require_parameters": True}}
        eff = (output_config or {}).get("effort")
        if eff:
            body["reasoning"] = {"effort": eff}
        delay = 2.0
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.p.max_retries + 1):
            try:
                req = urllib.request.Request(URL, data=data, headers=self.p.headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.p.timeout) as r:
                    d = json.loads(r.read().decode("utf-8"))
                if d.get("choices"):
                    return from_openai(d)
                err = f"no choices: {str(d)[:300]}"
            except urllib.error.HTTPError as e:
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"OpenRouter HTTP {e.code}: {e.read()[:300]!r}") from None
                err = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                err = type(e).__name__
            if attempt == self.p.max_retries:
                raise RuntimeError(f"OpenRouter call failed after retries: {err}")
            time.sleep(delay)
            delay = min(delay * 2, 60)


class OpenRouterClient:
    def __init__(self, max_retries: int = 6, timeout: float = 600.0):
        self.max_retries = max_retries
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json",
                        "X-Title": "pattern-agent-benchmark"}
        self.messages = _Messages(self)


def make_openrouter_client(max_retries: int = 6) -> OpenRouterClient:
    return OpenRouterClient(max_retries=max_retries)
