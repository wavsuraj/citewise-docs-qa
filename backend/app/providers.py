"""Model providers behind small interfaces, so the app can swap OpenAI, Anthropic or an offline fake."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

from .config import Settings

# USD per 1M tokens (input, output). Update when providers change prices.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "text-embedding-3-small": (0.02, 0.0),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "fake": (0.0, 0.0),
}


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0


# ---------------------------------------------------------------- embeddings
class Embedder:
    model = "fake"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder(Embedder):
    """Deterministic hashed bag-of-words vectors. Good enough for tests and offline demos."""

    model = "fake"

    def __init__(self, dim: int):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in _WORD.findall(t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class OpenAIEmbedder(Embedder):
    def __init__(self, s: Settings):
        self.model = s.embed_model
        self.key = s.openai_api_key

    def embed(self, texts: list[str]) -> list[list[float]]:
        r = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.model, "input": texts},
            timeout=60,
        )
        r.raise_for_status()
        return [d["embedding"] for d in r.json()["data"]]


# ---------------------------------------------------------------- chat
class ChatModel:
    model = "fake"

    def stream(self, system: str, user: str, usage: Usage) -> Iterator[str]:
        raise NotImplementedError

    def complete(self, system: str, user: str, usage: Usage | None = None) -> str:
        return "".join(self.stream(system, user, usage or Usage()))


class FakeChat(ChatModel):
    """Extractive answer: returns the most relevant sentence of the first source, with its citation.

    For the judge prompt it returns a JSON verdict based on word overlap.
    """

    model = "fake"

    def stream(self, system: str, user: str, usage: Usage) -> Iterator[str]:
        usage.tokens_in += approx_tokens(system + user)
        if '"faithful"' in system:
            ans = user.split("ANSWER:", 1)[-1]
            ctx = user.split("ANSWER:", 1)[0]
            aw = set(_WORD.findall(ans.lower())) - {"1", "2", "3", "4", "5"}
            cw = set(_WORD.findall(ctx.lower()))
            score = len(aw & cw) / max(1, len(aw))
            text = json.dumps({"faithful": score >= 0.8, "score": round(score, 2), "reason": "word overlap"})
        else:
            q = set(_WORD.findall(user.split("QUESTION:", 1)[-1].lower()))
            m = re.search(r"\[1\][^\n]*\n(.+?)\n\n(?:\[2\]|QUESTION:)", user, re.S)
            if not m:
                text = "I don't know based on the provided documents."
            else:
                sents = re.split(r"(?<=[.!?])\s+", m.group(1).strip())
                best = max(sents, key=lambda s: len(q & set(_WORD.findall(s.lower()))))
                text = f"{best.strip()} [1]"
        usage.tokens_out += approx_tokens(text)
        for i in range(0, len(text), 12):
            yield text[i : i + 12]


class OpenAIChat(ChatModel):
    def __init__(self, s: Settings, model: str | None = None):
        self.model = model or s.chat_model
        self.key = s.openai_api_key

    def stream(self, system: str, user: str, usage: Usage) -> Iterator[str]:
        body = {
            "model": self.model,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        with httpx.stream(
            "POST", "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                evt = json.loads(line[6:])
                if evt.get("usage"):
                    usage.tokens_in += evt["usage"]["prompt_tokens"]
                    usage.tokens_out += evt["usage"]["completion_tokens"]
                for ch in evt.get("choices", []):
                    delta = ch.get("delta", {}).get("content")
                    if delta:
                        yield delta


class AnthropicChat(ChatModel):
    def __init__(self, s: Settings, model: str | None = None):
        self.model = model or s.chat_model
        self.key = s.anthropic_api_key

    def stream(self, system: str, user: str, usage: Usage) -> Iterator[str]:
        body = {
            "model": self.model, "max_tokens": 1024, "temperature": 0, "stream": True,
            "system": system, "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        with httpx.stream("POST", "https://api.anthropic.com/v1/messages", headers=headers, json=body, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                evt = json.loads(line[6:])
                t = evt.get("type")
                if t == "message_start":
                    usage.tokens_in += evt["message"]["usage"]["input_tokens"]
                elif t == "message_delta":
                    usage.tokens_out += evt.get("usage", {}).get("output_tokens", 0)
                elif t == "content_block_delta" and evt["delta"].get("type") == "text_delta":
                    yield evt["delta"]["text"]


def make_embedder(s: Settings) -> Embedder:
    return OpenAIEmbedder(s) if s.embed_provider == "openai" else FakeEmbedder(s.embed_dim)


def make_chat(s: Settings, model: str | None = None) -> ChatModel:
    if s.chat_provider == "openai":
        return OpenAIChat(s, model)
    if s.chat_provider == "anthropic":
        return AnthropicChat(s, model)
    return FakeChat()
