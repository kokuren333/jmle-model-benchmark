"""Deterministic CPU-only mock backend for dry runs and unit tests.

The tokenizer is character-level (one token per Unicode code point), so the
prefix property trivially holds and every label is exactly one token.
Pseudo-logprobs are derived from a SHA-256 hash of (context, token), making
dry runs fully reproducible without any model weights or GPU.

Nothing produced by this backend is a measurement; it exists to exercise
the runner pipeline (config -> prompts -> boundary checks -> scoring ->
items.jsonl -> existing score.py) end to end.
"""
from __future__ import annotations

import hashlib
from typing import Optional

from .base import GenerationResult

_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    " **：。、正解は回答\n・（）()「」"
)


class _MockLogprobVector:
    def __init__(self, context_key: str):
        self._ctx = context_key

    def _pseudo_logprob(self, token_id: int) -> float:
        h = hashlib.sha256(f"{self._ctx}:{token_id}".encode("utf-8")).digest()
        x = int.from_bytes(h[:8], "big") / 2**64
        return -10.0 * x  # in [-10, 0)

    def logprob_of(self, token_id: int) -> float:
        return self._pseudo_logprob(token_id)

    def top_tokens(self, n: int, exclude: set[int] = frozenset()) -> list[dict]:
        import math

        cands = {ord(c) for c in _ALPHABET}
        scored = sorted(
            ((self._pseudo_logprob(t), t) for t in cands if t not in exclude),
            reverse=True,
        )
        return [
            {
                "token_id": t,
                "token_str": chr(t),
                "logprob": lp,
                "prob": float(math.exp(lp)),
            }
            for lp, t in scored[:n]
        ]


class MockBackend:
    name = "mock"

    def __init__(self, model_path: str = "mock://local", **_ignored):
        self.model_path = model_path

    def load(self) -> dict:
        return {"load_ms": 0.0, "mock": True, "model_class": "MockBackend"}

    def tokenize(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(t) for t in token_ids)

    def render_generation_prompt(self, user_text: str, enable_thinking: bool) -> str:
        think = "<think>\n" if enable_thinking else ""
        return f"<mock-template>\n{user_text}\n<assistant>\n{think}"

    def next_token_logprobs(self, input_ids: list[int]) -> _MockLogprobVector:
        return _MockLogprobVector(context_key=",".join(map(str, input_ids[-32:])))

    def generate(self, input_ids: list[int], max_new_tokens: int) -> GenerationResult:
        text = "（モック思考）選択肢を一つずつ検討する。"
        ids = self.tokenize(text)[:max_new_tokens]
        return GenerationResult(
            token_ids=ids,
            text=self.decode(ids),
            stop_reason="budget" if len(ids) >= max_new_tokens else "eos",
            n_tokens=len(ids),
            generation_ms=0.0,
            time_to_first_token_ms=0.0,
        )

    def chat_template_text(self) -> Optional[str]:
        return "<mock-template>\n{user}\n<assistant>\n"

    def peak_vram_mib(self) -> Optional[float]:
        return None

    def metadata(self) -> dict:
        return {"backend": self.name, "model_path": self.model_path, "mock": True}
