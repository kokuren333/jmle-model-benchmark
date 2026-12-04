"""CPU-only tests for the local-model runner (no GPU, no model weights)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import yaml  # noqa: E402

from runners import probability, prompt as prompt_mod, runner_core  # noqa: E402
from runners.mock_backend import MockBackend  # noqa: E402


class FakeVector:
    def __init__(self, logps):
        self._logps = logps

    def logprob_of(self, token_id):
        return self._logps[token_id]

    def top_tokens(self, n, exclude=frozenset()):
        items = sorted(
            ((lp, t) for t, lp in self._logps.items() if t not in exclude),
            reverse=True,
        )
        return [
            {"token_id": t, "token_str": str(t), "logprob": lp, "prob": math.exp(lp)}
            for lp, t in items[:n]
        ]


def make_item(select_k=1, gold=("a",)):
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
        "select_k": select_k,
        "question": "テスト問題文",
        "options": {"a": "選択肢1", "b": "選択肢2", "c": "選択肢3"},
        "gold": gold,
    }


def test_extract_scores_math():
    vec = FakeVector({1: math.log(0.30), 2: math.log(0.10), 3: math.log(0.05)})
    out = probability.extract_option_scores(vec, {"a": 1, "b": 2}, ["a", "b"])
    assert abs(out["option_probability_mass"] - 0.40) < 1e-9
    assert abs(out["probabilities"]["a"] - 0.75) < 1e-9
    assert abs(out["probabilities"]["b"] - 0.25) < 1e-9
    assert out["missing_labels"] == []


def test_extract_scores_missing_is_none_not_zero():
    vec = FakeVector({1: math.log(0.30)})
    out = probability.extract_option_scores(vec, {"a": 1}, ["a", "b"])
    assert out["probabilities"] is None
    assert out["option_probability_mass"] is None
    assert out["option_logprobs"]["b"] is None  # never zero-filled
    assert out["missing_labels"] == ["b"]


def _char_tokenize(text):
    return [ord(c) for c in text]


def _char_decode(ids):
    return "".join(chr(i) for i in ids)


def test_boundary_ok_char_tokenizer():
    base_ids, info, label_tok = probability.verify_label_boundaries(
        _char_tokenize, _char_decode, "prompt回答：**", ["a", "b"]
    )
    assert info["a"]["boundary_ok"] and info["b"]["boundary_ok"]
    assert label_tok == {"a": ord("a"), "b": ord("b")}
    assert base_ids == _char_tokenize("prompt回答：**")


def test_boundary_fail_when_label_merges():
    # Tokenizer that merges the final "：" + label into a single token:
    # the base tokenization is then not a prefix of the full tokenization.
    def merging_tokenize(text):
        if text.endswith("：a"):
            return [ord(c) for c in text[:-2]] + [0x110000]
        return [ord(c) for c in text]

    _, info, label_tok = probability.verify_label_boundaries(
        merging_tokenize, _char_decode, "回答：", ["a"]
    )
    assert info["a"]["boundary_ok"] is False
    assert info["a"]["prefix_property"] is False
    assert "a" not in label_tok


def test_prompt_rendering_matches_phase0_format():
    item = make_item()
    assert prompt_mod.render_user_text(item) == (
        "テスト問題文\n\na 選択肢1\nb 選択肢2\nc 選択肢3"
    )


def test_mock_direct_end_to_end():
    backend = MockBackend()
    backend.load()
    item = make_item()
    result = runner_core.score_direct(backend, item, "回答：**")
    assert result["boundary_all_ok"]
    assert result["probabilities"] is not None
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-9
    assert 0.0 < result["option_probability_mass"] <= 1.0
    rec = runner_core.assemble_record(
        item, "direct", "P01", "回答：**", result, backend.metadata(), 0.0
    )
    assert rec["status"] == "ok"
    assert len(rec["prediction"]) == 1
    assert rec["option_probability_mass"] is not None
    assert rec["reasoning_enabled"] is False


def test_mock_reasoned_end_to_end():
    backend = MockBackend()
    backend.load()
    item = make_item()
    result = runner_core.score_reasoned(backend, item, "回答：**", 1024)
    assert result["reasoning"] is not None
    assert result["reasoning"]["truncated"] is False
    assert result["reasoning"]["boundary_verified"]
    rec = runner_core.assemble_record(
        item, "reasoned", "P01", "回答：**", result, backend.metadata(), 0.0
    )
    assert rec["status"] == "ok"
    assert rec["reasoning_enabled"] is True
    assert rec["reasoning_tokens"] > 0


def test_example_config_parses():
    cfg = yaml.safe_load((ROOT / "configs" / "local_matrix.example.yaml").read_text(encoding="utf-8"))
    assert cfg["prefixes"]["P01"] == "回答：**"
    assert {e["condition"] for e in cfg["matrix"]} == {"direct", "reasoned"}
    for e in cfg["matrix"]:
        assert e["answer_prefix_id"] in cfg["prefixes"]
