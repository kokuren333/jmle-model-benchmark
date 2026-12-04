"""CPU-only tests for the llama.cpp backend (fake llama-server transport).

No GPU, no server process, no model weights: the backend's HTTP layer is
injected with an in-memory fake implementing /health, /props, /tokenize,
/detokenize, /apply-template and /completion with a character tokenizer,
mirroring the shape of the real llama-server responses (Phase 0.3-0.5).
"""
import math
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runners import runner_core  # noqa: E402
from runners.llama_cpp_backend import (  # noqa: E402
    LlamaCppBackend,
    LogprobUnavailableError,
)

# Fixed fake distribution over labels: a .5 / b .3 / c .12 / d .05 / e .03
_LABEL_LOGP = {
    "a": math.log(0.5),
    "b": math.log(0.3),
    "c": math.log(0.12),
    "d": math.log(0.05),
    "e": math.log(0.03),
}


class FakeLlamaServer:
    """In-memory llama-server stand-in (character tokenizer)."""

    def __init__(self, hide_until_n_probs=None, never_return=()):
        # label -> only returned once n_probs >= threshold (escalation test)
        self.hide_until = dict(hide_until_n_probs or {})
        self.never_return = set(never_return)
        self.completion_calls = []  # payloads, for assertions
        self.template_kwargs = []

    def __call__(self, method, url, payload, timeout):
        path = url.split("/", 3)[-1]
        if path == "health":
            return {"status": "ok"}
        if path == "props":
            return {
                "chat_template": "<fake-template>",
                "build_info": "b9999-fake",
                "model": "fake.gguf",
                "n_ctx": 4096,
            }
        if path == "tokenize":
            return {"tokens": self._tok(payload["content"],
                                         payload.get("add_special", False))}
        if path == "detokenize":
            return {"content": "".join(
                "<bos>" if t == 2 else chr(t) for t in payload["tokens"])}
        if path == "apply-template":
            kwargs = payload.get("chat_template_kwargs", {})
            self.template_kwargs.append(kwargs)
            user = payload["messages"][0]["content"]
            think = "<|think|>\n" if kwargs.get("enable_thinking") else ""
            return {"prompt": f"<fake>\n{user}\n<assistant>\n{think}"}
        if path == "completion":
            self.completion_calls.append(payload)
            if payload.get("n_probs") is not None:
                return {"completion_probabilities": [
                    {"top_logprobs": self._top_logprobs(payload["n_probs"])}
                ]}
            return self._generate(payload)
        raise AssertionError(f"unexpected path {path}")

    @staticmethod
    def _tok(content, add_special=False):
        ids = []
        if add_special:
            ids.append(2)  # BOS, as the real server reports for ""
        if content.startswith("<bos>"):
            if not add_special:
                ids.append(2)
            content = content[len("<bos>"):]
        ids.extend(ord(c) for c in content)
        return ids

    def _top_logprobs(self, n_probs):
        entries = []
        for lab, lp in _LABEL_LOGP.items():
            if lab in self.never_return:
                continue
            if n_probs < self.hide_until.get(lab, 0):
                continue
            entries.append({"id": ord(lab), "token": lab, "logprob": lp})
        # filler tokens below every label
        for i, ch in enumerate("xyz"):
            entries.append(
                {"id": ord(ch), "token": ch, "logprob": math.log(0.001 / (i + 1))}
            )
        entries.sort(key=lambda e: -e["logprob"])
        return entries[:n_probs]

    def _generate(self, payload):
        text = "思考テキスト"
        ids = [ord(c) for c in text][: payload["n_predict"]]
        truncated = len(ids) >= payload["n_predict"]
        return {
            "content": "".join(chr(t) for t in ids),
            # the real server leaves this empty unless return_tokens=true
            "tokens": ids if payload.get("return_tokens") else [],
            "tokens_predicted": len(ids),
            "stop_type": "limit" if truncated else "eos",
            "truncated": truncated,
        }


def make_backend(fake=None, **kwargs):
    fake = fake or FakeLlamaServer()
    backend = LlamaCppBackend(
        server_url="http://fake-server",
        transport=fake,
        **kwargs,
    )
    backend.load()
    return backend


def make_item():
    return {
        "question_id": "2099A001",
        "year": 2099,
        "block": "A",
        "number": 1,
        "clinical_area": None,
        "image_dependency": None,
        "has_image_reference": False,
        "is_calc": False,
        "is_linked": False,
        "is_case_based": False,
        "has_unpublished_image": False,
        "select_k": 1,
        "question": "テスト問題文",
        "options": {"a": "選択肢1", "b": "選択肢2", "c": "選択肢3",
                    "d": "選択肢4", "e": "選択肢5"},
        "gold": ("a",),
    }


def test_tokenize_decode_roundtrip():
    backend = make_backend()
    ids = backend.tokenize("回答：**a")
    assert backend.decode(ids) == "回答：**a"
    assert ids[-1] == ord("a")


def test_render_prompt_passes_enable_thinking():
    fake = FakeLlamaServer()
    backend = make_backend(fake)
    plain = backend.render_generation_prompt("質問", enable_thinking=False)
    think = backend.render_generation_prompt("質問", enable_thinking=True)
    assert "<|think|>" not in plain
    assert "<|think|>" in think
    assert fake.template_kwargs == [
        {"enable_thinking": False},
        {"enable_thinking": True},
    ]


def test_logprob_vector_basic():
    backend = make_backend()
    vec = backend.next_token_logprobs([1, 2, 3])
    assert abs(vec.logprob_of(ord("a")) - math.log(0.5)) < 1e-12
    top = vec.top_tokens(2, exclude={ord("a"), ord("b"), ord("c"),
                                     ord("d"), ord("e")})
    assert [t["token_str"] for t in top] == ["x", "y"]


def test_logprob_escalation_on_missing_label():
    fake = FakeLlamaServer(hide_until_n_probs={"e": 1600})
    backend = make_backend(fake, initial_n_probs=200)
    vec = backend.next_token_logprobs([1, 2, 3])
    assert abs(vec.logprob_of(ord("e")) - math.log(0.03)) < 1e-12
    n_probs_used = [c["n_probs"] for c in fake.completion_calls]
    assert n_probs_used == [200, 1600]  # escalated exactly once


def test_logprob_unavailable_raises_never_fabricates():
    fake = FakeLlamaServer(never_return={"e"})
    backend = make_backend(fake, initial_n_probs=200, max_n_probs=1600)
    vec = backend.next_token_logprobs([1, 2, 3])
    with pytest.raises(LogprobUnavailableError):
        vec.logprob_of(ord("e"))


def test_generate_stop_reason_mapping():
    backend = make_backend()
    gen = backend.generate([1, 2, 3], max_new_tokens=100)
    assert gen.stop_reason == "eos"
    assert gen.text == "思考テキスト"
    assert gen.token_ids == [ord(c) for c in "思考テキスト"]
    gen = backend.generate([1, 2, 3], max_new_tokens=2)
    assert gen.stop_reason == "budget"
    assert gen.n_tokens == 2


def test_score_direct_end_to_end():
    backend = make_backend()
    item = make_item()
    result = runner_core.score_direct(backend, item, "回答：**")
    assert result["boundary_all_ok"]
    assert result["missing_labels"] == []
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-9
    assert abs(result["option_probability_mass"] - 1.0) < 1e-9
    rec = runner_core.assemble_record(
        item, "direct", "P01", "回答：**", result, backend.metadata(), 0.0
    )
    assert rec["status"] == "ok"
    assert rec["prediction"] == ["a"]
    assert rec["backend"] == "llama_cpp"


def test_score_reasoned_two_stage_end_to_end():
    backend = make_backend()
    item = make_item()
    result = runner_core.score_reasoned(backend, item, "回答：**", 100)
    assert result["reasoning"] is not None
    assert result["reasoning"]["boundary_verified"] is True
    assert result["reasoning"]["token_ids"] == [ord(c) for c in "思考テキスト"]
    assert result["probabilities"] is not None
    rec = runner_core.assemble_record(
        item, "reasoned", "P01", "回答：**", result, backend.metadata(), 0.0
    )
    assert rec["status"] == "ok"
    assert rec["reasoning_enabled"] is True


def test_render_prompt_restores_bos():
    backend = make_backend()
    assert backend._bos_id == 2  # discovered from the fake vocab at load
    prompt = backend.render_generation_prompt("質問", enable_thinking=False)
    assert prompt.startswith("<bos>")
    assert backend.tokenize(prompt)[0] == 2
    # no double BOS when the template already includes it
    assert backend.tokenize(prompt).count(2) == 1


def test_make_backend_llama_cpp_wiring():
    import run_local_benchmark

    backend = run_local_benchmark.make_backend(
        {
            "backend": "llama_cpp",
            "path": "/models/medgemma-2-E4B-it-BF16.gguf",
            "ctx_size": 8192,
            "n_probs": 200,
        },
        dry_run=False,
    )
    assert isinstance(backend, LlamaCppBackend)
    assert backend.gguf_path == "/models/medgemma-2-E4B-it-BF16.gguf"
    assert backend.ctx_size == 8192
    assert backend.initial_n_probs == 200


def test_llama_cpp_config_parses():
    cfg = yaml.safe_load(
        (ROOT / "configs" / "medgemma2_llama_cpp.yaml").read_text(encoding="utf-8")
    )
    assert cfg["prefixes"]["P01"] == "回答：**"
    kinds = {(e["model"]["id"], e["condition"]) for e in cfg["matrix"]}
    assert ("google/medgemma-2-E4B-it", "direct") in kinds
    assert ("google/medgemma-2-26B-A4B-it", "reasoned") in kinds
    for e in cfg["matrix"]:
        assert e["model"]["backend"] == "llama_cpp"
        assert e["model"]["path"].endswith(".gguf")
        assert e["answer_prefix_id"] in cfg["prefixes"]
