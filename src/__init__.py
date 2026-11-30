"""Core package for Indonesia News Retrieval System."""

from .preprocessing import TextPreprocessor
from .ir_models import (
    BM25Retriever,
    BooleanRetriever,
    Document,
    InvertedIndex,
    SearchResult,
    VSMRetriever,
)
from .evaluation import (
    average_precision,
    evaluate_queries,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "TextPreprocessor",
    "Document",
    "SearchResult",
    "InvertedIndex",
    "BooleanRetriever",
    "VSMRetriever",
    "BM25Retriever",
    "precision_at_k",
    "recall_at_k",
    "average_precision",
    "reciprocal_rank",
    "evaluate_queries",
]
