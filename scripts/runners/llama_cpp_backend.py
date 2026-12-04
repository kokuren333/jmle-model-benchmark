"""llama.cpp backend — production route via llama-server.

Implemented against the approach verified in Phase 0.3 / 0.4 / 0.5
(see ``runs/phase0_3`` … ``runs/phase0_5``):

- The server is started with the model's GGUF (``-ngl``, ``-c``), or an
  already-running server is attached to via ``server_url``.
- ``next_token_logprobs``: POST /completion with the prompt as a token-id
  array, ``n_predict: 1``, ``temperature: 0``, ``n_probs`` (default 200),
  ``post_sampling_probs: false``. The returned ``top_logprobs`` of the
  single generated position are the raw (pre-sampling) next-token
  distribution at the answer position.
- If an option label is missing from the returned top-N, the request is
  retried with a larger ``n_probs`` (escalation ladder inside
  :class:`_LlamaLogprobVector`); if it is still missing at the top of the
  ladder, :class:`LogprobUnavailableError` is raised and the runner
  records the item as an error. A missing label is never zero-filled,
  and grammar / logit-bias constrained distributions are never used.
- ``generate``: POST /completion with ``n_predict`` = the reasoning
  budget and ``return_tokens: true`` (without it the server leaves the
  response's ``tokens`` field empty — measured in the first smoke run);
  the returned token ids are preserved for the two-stage Reasoned
  scoring (no re-templating). An empty token list alongside a non-empty
  generation is treated as an error, never silently accepted.
- ``render_generation_prompt``: POST /apply-template with
  ``chat_template_kwargs: {"enable_thinking": ...}`` so the template is
  rendered by the same engine that runs the model. Tokenization uses the
  server's /tokenize (verified in Phase 0.3/0.5 to reproduce the HF
  tokenizer's ids exactly for these checkpoints).
- BOS: llama.cpp's /apply-template omits the BOS token from the rendered
  string (the server adds it itself for text prompts), while the HF
  rendering starts with ``<bos>``. Measured in the first smoke run: every
  prompt came out exactly one token short and the option distributions
  shifted (max normalized diff 0.30 vs Phase 0.3). Since the runner
  passes token ids, the backend restores the BOS text at render time:
  the BOS id is discovered from the server's own vocab at load
  (``/tokenize`` with ``add_special`` on an empty string) and the BOS
  piece is prepended when the rendered prompt does not already start
  with it.

Backends never see gold answers; this one is no exception.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from .base import GenerationResult

# transport(method, url, payload_or_None, timeout_s) -> parsed JSON dict
Transport = Callable[[str, str, Optional[dict], float], dict]


class LogprobUnavailableError(RuntimeError):
    """A token's logprob stayed outside the returned top-N distribution."""


_STOP_REASON_MAP = {
    "eos": "eos",      # stopped on EOS / an end-of-generation token
    "word": "eos",     # stopped on a stopping word (not used by the runner)
    "limit": "budget",  # hit n_predict
    "none": "error",
}


def _urllib_transport(method: str, url: str, payload: Optional[dict],
                      timeout: float) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = ""
        if e.fp is not None:
            body = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(
            f"llama-server {method} {url} -> HTTP {e.code}: {body}"
        ) from e


class _LlamaLogprobVector:
    """LogprobVector over llama-server's top-N next-token distribution.

    Only the top-N entries are returned per request. ``logprob_of`` for a
    token outside the fetched set re-queries with a larger ``n_probs``
    instead of fabricating a value; if the token is still missing at the
    top of the ladder, :class:`LogprobUnavailableError` is raised.
    """

    def __init__(self, refetch: Callable[[int], list[dict]],
                 entries: list[dict], n_probs: int, ladder: list[int]):
        self._refetch = refetch
        self._n_probs = n_probs
        self._ladder = list(ladder)
        self._set_entries(entries)

    def _set_entries(self, entries: list[dict]):
        self._entries = entries
        self._by_id = {e["token_id"]: e for e in entries}

    def _escalate(self) -> bool:
        while self._ladder:
            nxt = self._ladder.pop(0)
            if nxt <= self._n_probs:
                continue
            self._set_entries(self._refetch(nxt))
            self._n_probs = nxt
            return True
        return False

    def logprob_of(self, token_id: int) -> float:
        while token_id not in self._by_id:
            if not self._escalate():
                raise LogprobUnavailableError(
                    f"token {token_id} not in top-{self._n_probs} "
                    "next-token distribution"
                )
        return float(self._by_id[token_id]["logprob"])

    def top_tokens(self, n: int, exclude: set[int] = frozenset()) -> list[dict]:
        while True:
            out = [
                dict(e) for e in self._entries if e["token_id"] not in exclude
            ][:n]
            if len(out) >= n or not self._escalate():
                return out


class LlamaCppBackend:
    name = "llama_cpp"

    def __init__(
        self,
        gguf_path: Optional[str] = None,
        *,
        server_url: Optional[str] = None,
        server_binary: Optional[str] = None,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        n_gpu_layers: int = 99,
        ctx_size: int = 4096,
        extra_server_args: tuple = (),
        startup_timeout_s: float = 600.0,
        request_timeout_s: float = 1800.0,
        initial_n_probs: int = 200,
        max_n_probs: int = 262144,
        transport: Optional[Transport] = None,
    ):
        self.gguf_path = gguf_path
        self._attach = server_url is not None
        self.server_url = server_url.rstrip("/") if server_url else None
        self.server_binary = server_binary
        self.host = host
        self.port = port
        self.n_gpu_layers = int(n_gpu_layers)
        self.ctx_size = int(ctx_size)
        self.extra_server_args = tuple(extra_server_args)
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.initial_n_probs = int(initial_n_probs)
        self.max_n_probs = int(max_n_probs)
        self._transport = transport or _urllib_transport
        self._proc: Optional[subprocess.Popen] = None
        self._log_fh = None
        self._props: dict = {}
        self._load_info: dict = {}
        self._bos_id: int | None = None
        self._bos_text: str | None = None
        self._loaded = False
        self._atexit_registered = False

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> dict:
        t0 = time.perf_counter()
        if not self._attach:
            self._start_server()
        self._wait_healthy()
        try:
            self._props = self._get("/props")
        except Exception:
            self._props = {}
        self._loaded = True
        self._discover_bos()
        load_ms = (time.perf_counter() - t0) * 1e3
        self._load_info = {
            "load_ms": load_ms,
            "server_url": self.server_url,
            "spawned_server": self._proc is not None,
            "llama_cpp_build": self._props.get("build_info"),
            "server_model": self._props.get("model"),
            "n_ctx": self._props.get("n_ctx"),
            "bos_token_id": self._bos_id,
        }
        return dict(self._load_info)

    def _discover_bos(self):
        """Find the BOS token (if the vocab adds one) via the server.

        ``/tokenize`` of an empty string with ``add_special`` returns the
        special tokens the server itself would prepend. The BOS piece is
        kept only if it round-trips (detokenize -> tokenize) as a single
        token, so :meth:`render_generation_prompt` can safely prepend it
        as text.
        """
        self._bos_id = None
        self._bos_text = None
        try:
            resp = self._post(
                "/tokenize",
                {"content": "", "add_special": True, "parse_special": True},
            )
            tokens = resp.get("tokens") or []
            if not tokens:
                return
            bos_id = int(tokens[0])
            piece = self.decode([bos_id])
            if piece and self.tokenize(piece) == [bos_id]:
                self._bos_id = bos_id
                self._bos_text = piece
        except Exception:
            self._bos_id = None
            self._bos_text = None

    def _resolve_binary(self) -> str:
        candidates = [
            self.server_binary,
            os.environ.get("LLAMA_SERVER_BINARY"),
            str(Path.home() / "tools" / "llama.cpp" / "build" / "bin" / "llama-server"),
            shutil.which("llama-server"),
        ]
        for cand in candidates:
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        raise RuntimeError(
            "llama-server binary not found; pass server_binary or set "
            "LLAMA_SERVER_BINARY"
        )

    def _pick_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((self.host, 0))
            return int(s.getsockname()[1])

    def _start_server(self):
        if self.gguf_path is None:
            raise RuntimeError(
                "gguf_path is required when server_url is not given"
            )
        if not os.path.isfile(self.gguf_path):
            raise RuntimeError(f"GGUF file not found: {self.gguf_path}")
        binary = self._resolve_binary()
        port = self.port if self.port is not None else self._pick_port()
        self.port = port
        self.server_url = f"http://{self.host}:{port}"
        log_path = Path(f"/tmp/llama-server-{port}.log")
        self._log_fh = log_path.open("ab")
        args = [
            binary,
            "-m", str(self.gguf_path),
            "--host", self.host,
            "--port", str(port),
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "--jinja",
            *self.extra_server_args,
        ]
        self._proc = subprocess.Popen(
            args, stdout=self._log_fh, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._server_log_path = str(log_path)
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True

    def _wait_healthy(self):
        deadline = time.perf_counter() + self.startup_timeout_s
        while True:
            try:
                resp = self._get("/health", timeout=5.0)
                if isinstance(resp, dict) and resp.get("status") == "ok":
                    return
            except Exception:
                pass
            if self._proc is not None and self._proc.poll() is not None:
                tail = ""
                try:
                    tail = Path(self._server_log_path).read_bytes()[-2000:].decode(
                        "utf-8", "replace"
                    )
                except Exception:
                    pass
                raise RuntimeError(
                    f"llama-server exited with code {self._proc.returncode} "
                    f"during startup; log tail:\n{tail}"
                )
            if time.perf_counter() > deadline:
                raise RuntimeError(
                    f"llama-server at {self.server_url} not healthy within "
                    f"{self.startup_timeout_s:.0f}s"
                )
            time.sleep(0.5)

    def close(self):
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
        self._loaded = False

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- HTTP helpers --------------------------------------------------------

    def _require_loaded(self):
        if not self._loaded:
            raise RuntimeError("backend not loaded; call load() first")

    def _get(self, path: str, timeout: Optional[float] = None) -> dict:
        return self._transport(
            "GET", f"{self.server_url}{path}", None,
            self.request_timeout_s if timeout is None else timeout,
        )

    def _post(self, path: str, payload: dict) -> dict:
        return self._transport(
            "POST", f"{self.server_url}{path}", payload, self.request_timeout_s
        )

    # -- tokenizer -----------------------------------------------------------

    def tokenize(self, text: str) -> list[int]:
        self._require_loaded()
        resp = self._post(
            "/tokenize",
            {"content": text, "add_special": False, "parse_special": True},
        )
        return [int(t) for t in resp["tokens"]]

    def decode(self, token_ids: list[int]) -> str:
        self._require_loaded()
        resp = self._post("/detokenize", {"tokens": [int(t) for t in token_ids]})
        return str(resp["content"])

    def render_generation_prompt(self, user_text: str, enable_thinking: bool) -> str:
        self._require_loaded()
        resp = self._post(
            "/apply-template",
            {
                "messages": [{"role": "user", "content": user_text}],
                "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            },
        )
        prompt = resp.get("prompt")
        if not isinstance(prompt, str):
            raise RuntimeError(f"unexpected /apply-template response: {resp!r:.200}")
        if self._bos_id is not None and self._bos_text is not None:
            ids = self.tokenize(prompt)
            if not ids or ids[0] != self._bos_id:
                prompt = self._bos_text + prompt
        return prompt

    # -- inference -----------------------------------------------------------

    def _fetch_top(self, input_ids: list[int], n_probs: int) -> list[dict]:
        resp = self._post(
            "/completion",
            {
                "prompt": [int(t) for t in input_ids],
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": int(n_probs),
                "post_sampling_probs": False,
                "cache_prompt": False,
            },
        )
        probs = resp.get("completion_probabilities") or []
        if len(probs) != 1:
            raise RuntimeError(
                f"expected 1 completion_probabilities entry, got {len(probs)}"
            )
        entries = []
        for e in probs[0].get("top_logprobs") or []:
            tid = e.get("id")
            if tid is None:
                continue
            lp = float(e["logprob"])
            entries.append(
                {
                    "token_id": int(tid),
                    "token_str": e.get("token", ""),
                    "logprob": lp,
                    "prob": math.exp(lp),
                }
            )
        entries.sort(key=lambda x: -x["logprob"])
        return entries

    def _ladder(self) -> list[int]:
        ladder = []
        v = self.initial_n_probs
        while v < self.max_n_probs:
            v = min(v * 8, self.max_n_probs)
            ladder.append(v)
        return ladder

    def next_token_logprobs(self, input_ids: list[int]) -> _LlamaLogprobVector:
        self._require_loaded()
        entries = self._fetch_top(input_ids, self.initial_n_probs)
        return _LlamaLogprobVector(
            lambda n: self._fetch_top(input_ids, n),
            entries,
            self.initial_n_probs,
            self._ladder(),
        )

    def generate(self, input_ids: list[int], max_new_tokens: int) -> GenerationResult:
        self._require_loaded()
        t0 = time.perf_counter()
        resp = self._post(
            "/completion",
            {
                "prompt": [int(t) for t in input_ids],
                "n_predict": int(max_new_tokens),
                "temperature": 0.0,
                "cache_prompt": False,
                "return_tokens": True,
            },
        )
        gen_ms = (time.perf_counter() - t0) * 1e3
        tokens = resp.get("tokens")
        if tokens is None:
            raise RuntimeError(
                "llama-server /completion response has no 'tokens' field; "
                "generated token ids cannot be preserved"
            )
        token_ids = [int(t) for t in tokens]
        n_predicted = resp.get("tokens_predicted")
        if not token_ids and (n_predicted or resp.get("content")):
            raise RuntimeError(
                "llama-server returned an empty token list for a non-empty "
                f"generation (tokens_predicted={n_predicted}); refusing to "
                "score a Reasoned item without its trace token ids"
            )
        if resp.get("truncated"):
            stop_reason = "budget"
        else:
            stop_reason = _STOP_REASON_MAP.get(str(resp.get("stop_type")), "error")
        return GenerationResult(
            token_ids=token_ids,
            text=str(resp.get("content", "")),
            stop_reason=stop_reason,
            n_tokens=len(token_ids),
            generation_ms=gen_ms,
            time_to_first_token_ms=None,  # not exposed by non-streaming calls
        )

    # -- introspection ---------------------------------------------------------

    def chat_template_text(self) -> Optional[str]:
        if not self._props:
            return None
        template = self._props.get("chat_template")
        return template if isinstance(template, str) else None

    def peak_vram_mib(self) -> Optional[float]:
        if self._proc is None:
            return None
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if out.returncode != 0:
                return None
            for line in out.stdout.splitlines():
                pid_s, _, mem_s = line.partition(",")
                if int(pid_s.strip()) == self._proc.pid:
                    return float(mem_s.strip())
        except Exception:
            pass
        return None

    def metadata(self) -> dict:
        meta = {
            "backend": self.name,
            "model_path": self.gguf_path or self._props.get("model"),
            "server_url": self.server_url,
            "spawned_server": self._proc is not None,
            "n_gpu_layers": self.n_gpu_layers,
            "ctx_size": self.ctx_size,
            "initial_n_probs": self.initial_n_probs,
            "backend_commit": self._props.get("build_info"),
        }
        meta.update(self._load_info)
        return meta
