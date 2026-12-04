"""Transformers reference backend.

Raw-logit reference route: a single forward pass yields the full next-token
logprob distribution, so every option label can be scored without top-N
truncation concerns. This is the correctness reference against which the
llama.cpp route will later be cross-checked.

torch / transformers are imported lazily in :meth:`TransformersBackend.load`
so that importing this module (e.g. for config parsing or unit tests) never
touches CUDA.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

_DTYPE_MAP = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "float32": "float32",
    "fp32": "float32",
}


class _NumpyLogprobVector:
    """LogprobVector backed by a dense float32 log-softmax array."""

    def __init__(self, logprobs: np.ndarray, tokenizer):
        self._logp = logprobs
        self._tok = tokenizer

    def logprob_of(self, token_id: int) -> float:
        return float(self._logp[token_id])

    def top_tokens(self, n: int, exclude: set[int] = frozenset()) -> list[dict]:
        order = np.argsort(-self._logp)
        out = []
        for tid in order:
            tid = int(tid)
            if tid in exclude:
                continue
            lp = float(self._logp[tid])
            out.append(
                {
                    "token_id": tid,
                    "token_str": self._tok.decode([tid]),
                    "logprob": lp,
                    "prob": float(np.exp(lp)),
                }
            )
            if len(out) >= n:
                break
        return out


class TransformersBackend:
    name = "transformers"

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        device: str = "cuda",
        model_class: str = "auto",
        declared_revision: Optional[str] = None,
    ):
        self.model_path = model_path
        self.dtype = _DTYPE_MAP.get(str(dtype).lower(), str(dtype).lower())
        self.device = device
        self.model_class = model_class
        self.declared_revision = declared_revision
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._load_info: dict = {}
        self._template_kwargs_supported: Optional[bool] = None

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> dict:
        import torch
        import transformers
        from transformers import AutoTokenizer

        self._torch = torch
        t0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        cls = self._resolve_model_class(transformers)
        dtype = getattr(torch, self.dtype)
        kwargs = {"dtype": dtype}
        if self.device != "cpu":
            kwargs["device_map"] = self.device
        self._model = cls.from_pretrained(self.model_path, **kwargs)
        if self.device == "cpu":
            self._model = self._model.to("cpu")
        self._model.eval()
        load_ms = (time.perf_counter() - t0) * 1e3
        self._load_info = {
            "load_ms": load_ms,
            "model_class": cls.__name__,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "dtype": self.dtype,
            "device": self.device,
        }
        return dict(self._load_info)

    def _resolve_model_class(self, transformers):
        if self.model_class not in ("auto", "", None):
            return getattr(transformers, self.model_class)
        # MedGemma 2 / Gemma 4 checkpoints load as Gemma4ForConditionalGeneration
        # (measured in Phase 0). Fall back to generic classes for other models.
        for name in (
            "Gemma4ForConditionalGeneration",
            "AutoModelForImageTextToText",
            "AutoModelForCausalLM",
        ):
            cls = getattr(transformers, name, None)
            if cls is not None:
                return cls
        raise RuntimeError("no suitable transformers model class available")

    def _require_loaded(self):
        if self._model is None:
            raise RuntimeError("backend not loaded; call load() first")

    # -- tokenizer ---------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        self._require_loaded()
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, token_ids: list[int]) -> str:
        self._require_loaded()
        return self._tokenizer.decode(token_ids)

    def render_generation_prompt(self, user_text: str, enable_thinking: bool) -> str:
        self._require_loaded()
        msgs = [{"role": "user", "content": user_text}]
        if self._template_kwargs_supported is not False:
            try:
                out = self._tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                self._template_kwargs_supported = True
                return out
            except TypeError:
                self._template_kwargs_supported = False
        return self._tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    # -- inference ---------------------------------------------------------
    def next_token_logprobs(self, input_ids: list[int]) -> _NumpyLogprobVector:
        self._require_loaded()
        torch = self._torch
        ids = torch.tensor([input_ids], device=self._model.device)
        with torch.inference_mode():
            out = self._model(input_ids=ids)
        logits = out.logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        return _NumpyLogprobVector(logp.cpu().numpy(), self._tokenizer)

    def generate(self, input_ids: list[int], max_new_tokens: int):
        self._require_loaded()
        torch = self._torch
        from .base import GenerationResult

        ids = torch.tensor([input_ids], device=self._model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self._model.generate(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen_ms = (time.perf_counter() - t0) * 1e3
        gen_ids = out[0, ids.shape[1]:].tolist()
        eos = self._tokenizer.eos_token_id
        truncated = len(gen_ids) >= max_new_tokens and (
            not gen_ids or gen_ids[-1] != eos
        )
        return GenerationResult(
            token_ids=gen_ids,
            text=self._tokenizer.decode(gen_ids),
            stop_reason="budget" if truncated else "eos",
            n_tokens=len(gen_ids),
            generation_ms=gen_ms,
            time_to_first_token_ms=None,  # not measured in the reference route
        )

    # -- introspection -----------------------------------------------------
    def chat_template_text(self) -> Optional[str]:
        if self._tokenizer is None:
            return None
        return getattr(self._tokenizer, "chat_template", None)

    def peak_vram_mib(self) -> Optional[float]:
        if self._torch is None or self.device == "cpu":
            return None
        return self._torch.cuda.max_memory_allocated() / 2**20

    def metadata(self) -> dict:
        meta = {
            "backend": self.name,
            "model_path": self.model_path,
            "declared_revision": self.declared_revision,
            "template_kwargs_supported": self._template_kwargs_supported,
        }
        meta.update(self._load_info)
        return meta
