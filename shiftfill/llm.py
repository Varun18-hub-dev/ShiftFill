"""One small client for any OpenAI-compatible chat API: Groq, OpenAI, or a local model in Ollama.

The same code runs the large hosted model and, later, the fine-tuned small model served
locally, so the comparison is fair.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

class QuotaExhausted(RuntimeError):
    """The provider can't serve requests right now (daily quota used up, bad key, no balance).
    Runs stop and resume later instead of recording failed cases."""


def _load_dotenv(path: str = ".env") -> None:
    """Read KEY=value lines from .env into the environment (without overriding real env vars)."""
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

PRESETS = {
    # name: (base_url, default model, env var holding the key, $ per 1M input tokens, $ per 1M output tokens)
    # Prices are list prices used only to estimate cost; set PRICE_IN / PRICE_OUT to override.
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "GROQ_API_KEY", 0.15, 0.60),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY", 0.15, 0.60),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:3b", None, 0.0, 0.0),
    # DeepSeek peak list price (off-peak is half; cached input is far cheaper), so this overestimates.
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", "DEEPSEEK_API_KEY", 0.30, 1.20),
}


@dataclass
class Usage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.tokens_in += other.tokens_in
        self.tokens_out += other.tokens_out
        self.seconds += other.seconds


@dataclass
class ChatModel:
    provider: str = "groq"
    model: str | None = None
    base_url: str | None = None
    timeout: int = 120
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        url, default_model, key_env, p_in, p_out = PRESETS[self.provider]
        self.base_url = self.base_url or os.getenv("LLM_BASE_URL") or url
        self.model = self.model or os.getenv("LLM_MODEL") or default_model
        self.api_key = os.getenv(key_env) if key_env else "ollama"
        if key_env and not self.api_key:
            raise SystemExit(f"Set {key_env} (see .env.example).")
        self.price_in = float(os.getenv("PRICE_IN", p_in))
        self.price_out = float(os.getenv("PRICE_OUT", p_out))
        self.reasoning = "gpt-oss" in self.model

    def _extra(self) -> dict:
        # DeepSeek thinks by default; with tools that would require sending its reasoning back each turn.
        # The agent's steps are simple, so thinking is turned off (faster and cheaper).
        return {"thinking": {"type": "disabled"}} if self.provider == "deepseek" else {}

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def cost(self, u: Usage | None = None) -> float:
        u = u or self.usage
        return (u.tokens_in * self.price_in + u.tokens_out * self.price_out) / 1e6

    def _post(self, payload: dict) -> tuple[dict, Usage]:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
            # Groq's firewall rejects the default "Python-urllib" agent with error 1010.
            "User-Agent": "shiftfill/0.1 (+https://github.com/Varun18-hub-dev/ShiftFill)",
            "Accept": "application/json"})
        for attempt in range(6):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                wait = float(e.headers.get("retry-after") or 2 ** attempt * 3)
                if e.code == 429 and ("per day" in detail or wait > 120):
                    raise QuotaExhausted(f"Daily limit reached for {self.model}: {detail[:200]}") from e
                if e.code in (401, 402, 403) and "1010" not in detail:
                    what = {401: "API key rejected", 402: "account has no balance", 403: "access denied"}[e.code]
                    raise QuotaExhausted(f"{what} by {self.provider}: {detail[:200]}") from e
                if e.code in (429, 500, 502, 503) and attempt < 5:
                    print(f"  [{e.code}] waiting {wait:.0f}s and retrying...", flush=True)
                    time.sleep(min(wait, 90))
                    continue
                raise RuntimeError(f"HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < 5:
                    print(f"  [network] {e}; retrying...", flush=True)
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
        u = Usage(1, data.get("usage", {}).get("prompt_tokens", 0),
                  data.get("usage", {}).get("completion_tokens", 0), time.time() - t0)
        self.usage.add(u)
        return data, u

    def chat_tools(self, messages: list[dict], tools: list[dict], max_tokens: int = 800) -> tuple[dict, Usage]:
        """One agent step: the model either calls tools or replies with text.
        Returns a clean assistant message {role, content, tool_calls?} safe to send back next turn."""
        payload = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                   "temperature": 0, "max_tokens": max_tokens, **self._extra()}
        if self.reasoning:
            payload["max_tokens"] = max(max_tokens, 2048)
            payload["reasoning_effort"] = os.getenv("REASONING_EFFORT", "low")
        data, u = self._post(payload)
        m = data["choices"][0]["message"]
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["function"]["name"],
                                               "arguments": c["function"].get("arguments") or "{}"}}
                                 for c in m["tool_calls"]]
        return msg, u

    def chat_json(self, system: str, user: str, max_tokens: int = 300) -> tuple[dict, Usage]:
        """Send one request asking for a JSON object. Retries on rate limits and network errors."""
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            **self._extra(),
        }
        if self.reasoning:
            # Reasoning models spend tokens thinking before the answer; keep thinking short and leave room.
            payload["max_tokens"] = max(max_tokens, 2048)
            payload["reasoning_effort"] = os.getenv("REASONING_EFFORT", "low")
        data, u = self._post(payload)
        text = data["choices"][0]["message"].get("content") or ""
        try:
            return json.loads(text), u
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end + 1]), u
                except json.JSONDecodeError:
                    pass
            return {"_raw": text}, u


class ScriptedModel:
    """Test double: returns queued JSON replies. Used by the unit tests, never by the eval."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.usage = Usage()
        self.name = "scripted"
        self.prompts: list[str] = []

    def cost(self, u=None) -> float:
        return 0.0

    def chat_tools(self, messages, tools, max_tokens: int = 800):
        self.prompts.append(messages[-1].get("content") or "")
        u = Usage(1, sum(len(str(m.get("content") or "")) for m in messages) // 4, 20, 0.0)
        self.usage.add(u)
        nxt = self.replies.pop(0) if self.replies else {"content": "done"}
        msg = {"role": "assistant", "content": nxt.get("content", "")}
        if nxt.get("tool"):
            calls = nxt["tool"] if isinstance(nxt["tool"], list) else [nxt["tool"]]
            msg["tool_calls"] = [{"id": f"call_{len(self.prompts)}_{i}", "type": "function",
                                  "function": {"name": c[0], "arguments": json.dumps(c[1] if len(c) > 1 else {})}}
                                 for i, c in enumerate(calls)]
        return msg, u

    def chat_json(self, system: str, user: str, max_tokens: int = 300):
        self.prompts.append(user)
        u = Usage(1, len(user) // 4, 20, 0.0)
        self.usage.add(u)
        return (self.replies.pop(0) if self.replies else {}), u


def list_models(provider: str = "groq") -> list[str]:
    """Models this key can use (OpenAI-compatible /models endpoint)."""
    m = ChatModel(provider, "list")
    req = urllib.request.Request(f"{m.base_url}/models", headers={
        "Authorization": f"Bearer {m.api_key}", "User-Agent": "shiftfill/0.1", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    return sorted(x["id"] for x in data.get("data", []))


if __name__ == "__main__":
    import sys

    for mid in list_models(sys.argv[1] if len(sys.argv) > 1 else "groq"):
        print(mid)
