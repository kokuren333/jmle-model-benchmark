"""Prompt construction for local models.

The user-turn text reproduces the existing Jev protocol rendering used by
Phase 0 / 0.1: the question stem followed by one ``"<label> <text>"`` line
per option, in the original option order.

The answer prefix is appended by *manual string concatenation* to the
rendered generation prompt. ``apply_chat_template(...,
continue_final_message=True)`` is deliberately not used: it was measured
(Phase 0.1) to strip the trailing space of prefix P04 ("Answer: "), which
silently changes the token boundary under evaluation.
"""
from __future__ import annotations

from .base import Backend


def render_user_text(item: dict) -> str:
    opts = "\n".join(f"{k} {v}" for k, v in item["options"].items())
    return f"{item['question']}\n\n{opts}"


def build_scoring_text(
    backend: Backend, item: dict, answer_prefix: str, enable_thinking: bool
) -> str:
    """Full scoring text: chat template + generation prompt + fixed prefix."""
    prompt = backend.render_generation_prompt(
        render_user_text(item), enable_thinking=enable_thinking
    )
    return prompt + answer_prefix
