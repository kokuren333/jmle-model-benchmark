"""Backend abstraction for local-model inference.

A backend is responsible only for inference primitives:

- tokenization (text <-> token ids),
- chat-template rendering of the generation prompt,
- next-token logprob distributions at an arbitrary prefix,
- free generation (used by the Reasoned condition).

Backends never see the gold answers. Scoring (boundary verification,
option-probability extraction, top-k prediction) lives in
``probability.py`` / ``runner_core.py`` and is backend-agnostic.

Two implementations exist:

- ``transformers_backend.TransformersBackend`` — reference route (raw logits).
- ``mock_backend.MockBackend`` — deterministic CPU-only backend for dry runs.
- ``llama_cpp_backend.LlamaCppBackend`` — production route (llama-server).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable


@dataclass
class GenerationResult:
    """One free-generation call."""

    token_ids: list[int]
    text: str
    # "eos": generation stopped on EOS / template stop; "budget": hit the
    # max_new_tokens budget (reasoning truncated); "error": backend failure.
    stop_reason: str
    n_tokens: int
    generation_ms: float
    time_to_first_token_ms: Optional[float] = None


class LogprobVector(Protocol):
    """Read-only view of a next-token logprob distribution."""

    def logprob_of(self, token_id: int) -> float:
        """Natural-log probability of ``token_id`` at this position."""
        ...

    def top_tokens(self, n: int, exclude: set[int] = frozenset()) -> list[dict]:
        """Top-n tokens by logprob, skipping ``exclude``.

        Each entry: {"token_id", "token_str", "logprob", "prob"}.
        """
        ...


@runtime_checkable
class Backend(Protocol):
    """Inference backend interface used by the local runner."""

    name: str

    def load(self) -> dict:
        """Load model/tokenizer. Returns manifest info incl. ``load_ms``."""
        ...

    def tokenize(self, text: str) -> list[int]:
        """Tokenize without adding special tokens."""
        ...

    def decode(self, token_ids: list[int]) -> str:
        ...

    def render_generation_prompt(self, user_text: str, enable_thinking: bool) -> str:
        """Render the model's chat template up to the assistant turn start."""
        ...

    def next_token_logprobs(self, input_ids: list[int]) -> LogprobVector:
        """Next-token logprob distribution after consuming ``input_ids``."""
        ...

    def generate(self, input_ids: list[int], max_new_tokens: int) -> GenerationResult:
        """Greedy free generation continuing from ``input_ids``."""
        ...

    def chat_template_text(self) -> Optional[str]:
        """Raw chat template string (for manifest hashing), if available."""
        ...

    def metadata(self) -> dict:
        """Static backend/model metadata for the run manifest."""
        ...
