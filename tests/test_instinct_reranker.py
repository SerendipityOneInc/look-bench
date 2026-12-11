"""CPU-only wrapper tests with no optional packages or model downloads."""

import importlib.util
import logging
from pathlib import Path
import sys
from types import ModuleType

import pytest


@pytest.fixture
def wrapper(monkeypatch):
    # This minimal checkout lacks base.py and utils. Load the real registry,
    # reranker base, and wrapper directly, isolating unrelated dependencies.
    for name in ("look_bench", "look_bench.models", "look_bench.utils"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    log_module = ModuleType("look_bench.utils.logging")
    log_module.get_logger = logging.getLogger
    log_module.log_structured = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, log_module.__name__, log_module)

    base = ModuleType("look_bench.models.base")
    base.BaseModel = type("BaseModel", (), {})
    monkeypatch.setitem(sys.modules, base.__name__, base)
    torch = ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    monkeypatch.setitem(sys.modules, "torch", torch)
    pil = ModuleType("PIL")
    pil.Image = ModuleType("PIL.Image")
    pil.Image.Image = type("Image", (), {})
    monkeypatch.setitem(sys.modules, "PIL", pil)

    model_dir = Path(__file__).resolve().parents[1] / "look_bench" / "models"
    loaded = {}
    for name in ("reranker_base", "registry", "instinct_reranker"):
        qualified_name = f"look_bench.models.{name}"
        spec = importlib.util.spec_from_file_location(
            qualified_name, model_dir / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, qualified_name, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded["instinct_reranker"].InstinctRerankerModel, loaded["registry"]


@pytest.fixture
def fake_scorer(monkeypatch):
    class FakeInstinctReranker:
        def __init__(self, *args, **kwargs):
            self.init_args = args
            self.init_kwargs = kwargs
            self.model = object()
            self.calls = []

        def score(self, query, candidates, instruction):
            self.calls.append((query, candidates, instruction))
            return [3, 1][:len(candidates)]

    module = ModuleType("instinct_reranker")
    module.InstinctReranker = FakeInstinctReranker
    monkeypatch.setitem(sys.modules, "instinct_reranker", module)
    return FakeInstinctReranker


def test_registry(wrapper):
    cls, registry = wrapper
    assert registry.get_model("instinct-reranker") is cls
    metadata = registry.registry.get_model_metadata("instinct-reranker")
    assert metadata["task"] == "reranking"
    assert metadata["modality"] == "text"
    assert cls.supports_multimodal is False


def test_load_model(wrapper, fake_scorer):
    cls, _ = wrapper
    model, reranker = cls.load_model(
        "merged-checkpoint", max_length=512, batch_size=4,
        device="cpu", dtype="float32",
    )
    assert isinstance(reranker.scorer, fake_scorer)
    assert model is reranker.scorer.model
    assert reranker.scorer.init_args == ("merged-checkpoint",)
    assert reranker.scorer.init_kwargs == {
        "max_doc_tokens": 512, "batch_size": 4,
        "device": "cpu", "dtype": "float32",
    }
    assert reranker.instruction == (
        "Given a web search query, retrieve relevant passages that answer the query"
    )


def test_score_preserves_order_and_instruction(wrapper, fake_scorer, caplog):
    cls, _ = wrapper
    _, reranker = cls.load_model("merged-checkpoint", instruction="Find products")
    with caplog.at_level(logging.DEBUG):
        scores = reranker.score("shoes", ("first", "second"), query_image="image.png")
    assert scores == [3.0, 1.0]
    assert all(type(score) is float for score in scores)
    assert reranker.scorer.calls == [("shoes", ["first", "second"], "Find products")]
    assert "ignoring query_image" in caplog.text


def test_score_pair(wrapper, fake_scorer):
    cls, _ = wrapper
    _, reranker = cls.load_model("merged-checkpoint")
    assert reranker.score_pair("query", "preferred", "rejected") == (3.0, 1.0)
    assert reranker.scorer.calls == [
        ("query", ["preferred", "rejected"], cls.DEFAULT_INSTRUCTION)
    ]


def test_model_path_rejected(wrapper):
    cls, _ = wrapper
    with pytest.raises(ValueError, match="merged full weights"):
        cls.load_model("merged-checkpoint", model_path="adapter")


def test_empty_candidates(wrapper, fake_scorer):
    cls, _ = wrapper
    _, reranker = cls.load_model("merged-checkpoint")
    assert reranker.score("query", []) == []
    assert reranker.scorer.calls == []


def test_missing_optional_dependency(wrapper, monkeypatch):
    cls, _ = wrapper
    monkeypatch.setitem(sys.modules, "instinct_reranker", None)
    with pytest.raises(ImportError, match=r'pip install "look-bench\[instinct\]"'):
        cls.load_model("merged-checkpoint")
