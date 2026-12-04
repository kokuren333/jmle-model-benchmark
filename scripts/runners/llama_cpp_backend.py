"""llama.cpp backend — planned production route (not yet implemented).

Extension point for the llama-server based backend. Implementation plan
(see docs/LOCAL_RUNNER_NOTES.md and the design memo
CHATGPT_OPINION_JEV_MEDGEMMA_BENCH_2026-12-04.md, Step 4):

- Start ``llama-server`` with a pinned commit, ``--jinja``, concurrency 1.
- ``next_token_logprobs``: POST /completion with ``n_predict: 1``,
  ``temperature: -1`` (greedy + pre-sampling logits), ``n_probs`` large
  enough to cover all option labels, ``post_sampling_probs: false``,
  ``return_tokens: true``, ``cache_prompt: true``.
- If an option label is missing from the returned top-N, increase
  ``n_probs`` and retry; if it is still missing, raise — the item must be
  recorded as a probability-acquisition failure, never zero-filled.
  Grammar / logit-bias constrained distributions must not be substituted.
- ``generate``: POST /completion with the reasoning budget as
  ``n_predict``; keep the returned token ids for the two-stage Reasoned
  scoring (score options on prompt ids + generated ids + prefix ids,
  without re-templating).
- ``render_generation_prompt``: use the server's chat-template rendering
  (or the tokenizer of the source HF checkpoint) so that the template is
  identical to the Transformers reference route.

Cross-check requirement before production use: on a fixed question set,
option logprobs from this backend must agree with the Transformers
reference backend within numerical tolerance.
"""
from __future__ import annotations

from typing import Optional


class LlamaCppBackend:
    name = "llama_cpp"

    def __init__(self, server_url: str = "http://127.0.0.1:8080", **_kwargs):
        self.server_url = server_url

    def _pending(self):
        raise NotImplementedError(
            "llama.cpp backend is a stub; use the transformers backend. "
            "See docs/LOCAL_RUNNER_NOTES.md for the implementation plan."
        )

    def load(self) -> dict:
        self._pending()

    def tokenize(self, text: str) -> list[int]:
        self._pending()

    def decode(self, token_ids: list[int]) -> str:
        self._pending()

    def render_generation_prompt(self, user_text: str, enable_thinking: bool) -> str:
        self._pending()

    def next_token_logprobs(self, input_ids: list[int]):
        self._pending()

    def generate(self, input_ids: list[int], max_new_tokens: int):
        self._pending()

    def chat_template_text(self) -> Optional[str]:
        return None

    def peak_vram_mib(self) -> Optional[float]:
        return None

    def metadata(self) -> dict:
        return {"backend": self.name, "server_url": self.server_url}
