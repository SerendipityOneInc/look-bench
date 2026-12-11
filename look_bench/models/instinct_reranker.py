"""Instinct text reranker for LookBench, using the official scorer package."""

from typing import Any, List, Optional, Sequence, Tuple

from look_bench.utils.logging import get_logger
from .registry import register_model
from .reranker_base import BaseReranker

logger = get_logger(__name__)


@register_model("instinct-reranker", metadata={"task": "reranking", "modality": "text"})
class InstinctRerankerModel(BaseReranker):
    """Wrap the official Instinct scorer for merged, full-weight checkpoints."""

    supports_multimodal = False

    DEFAULT_INSTRUCTION = (
        "Given a web search query, retrieve relevant passages that answer the query"
    )

    def __init__(self, scorer: Any, instruction: str = DEFAULT_INSTRUCTION):
        """Store the official scorer and the task instruction used for scoring."""
        self.scorer = scorer
        self.instruction = instruction

    @classmethod
    def load_model(
        cls,
        model_name: str,
        model_path: Optional[str] = None,
        instruction: str = DEFAULT_INSTRUCTION,
        max_length: int = 2048,
        batch_size: int = 16,
        **kwargs: Any,
    ) -> Tuple[Any, "InstinctRerankerModel"]:
        """Load a merged checkpoint and return its model and reranker wrapper.

        Args:
            model_name: Merged model repo id or local checkpoint path
            model_path: Unsupported; Instinct checkpoints are full weights
            instruction: Task instruction passed to the official scorer
            max_length: Maximum document length in tokens
            batch_size: Candidates scored per forward pass
            **kwargs: Official scorer options, including device and dtype
        """
        if model_path:
            raise ValueError(
                "Instinct checkpoints are merged full weights, not adapters; "
                "pass the checkpoint as model_name instead of model_path"
            )

        try:
            from instinct_reranker import InstinctReranker
        except ImportError as exc:
            raise ImportError(
                'Instinct reranking requires: pip install "look-bench[instinct]"'
            ) from exc

        logger.info("Loading Instinct-Reranker: %s", model_name)
        scorer = InstinctReranker(
            model_name, max_doc_tokens=max_length, batch_size=batch_size, **kwargs
        )
        return scorer.model, cls(scorer, instruction)

    def score(
        self,
        query: str,
        candidates: Sequence[str],
        query_image: Optional[Any] = None,
    ) -> List[float]:
        """Return one relevance score per candidate, preserving input order.

        ``query_image`` is ignored because this reranker is text-only.
        """
        if query_image is not None:
            logger.debug("InstinctRerankerModel is text-only; ignoring query_image")

        candidates = list(candidates)
        if not candidates:
            return []
        return [float(score) for score in self.scorer.score(
            query, candidates, self.instruction
        )]
