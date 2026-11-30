"""From-scratch Information Retrieval models: Boolean, VSM (TF-IDF + Cosine), and BM25."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable

from .preprocessing import TextPreprocessor

@dataclass
class Document:
    """Represents a single news document in the collection."""

    doc_id: str
    title: str
    content: str
    date: str = ""
    category: str = ""
    source: str = ""
    url: str = ""
    image: str = ""
    tokens: list[str] = field(default_factory=list)
    title_tokens: list[str] = field(default_factory=list)

@dataclass
class SearchResult:
    """Represents a ranked retrieval result with transparent score breakdown."""

    rank: int
    doc_id: str
    title: str
    score: float
    date: str
    category: str
    source: str
    url: str
    snippet: str
    content: str
    matched_terms: list[str]
    image: str = ""
    term_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)

def build_snippet(content: str, query_terms: list[str], max_len: int = 240) -> str:
    """Extract a readable snippet centered around the first matched term."""
    text = re.sub(r"\s+", " ", content or "").strip()
    if len(text) <= max_len:
        return text

    lower_text = text.lower()
    first_pos = -1
    for term in query_terms:
        pos = lower_text.find(term.lower())
        if pos != -1 and (first_pos == -1 or pos < first_pos):
            first_pos = pos

    if first_pos == -1:
        return text[:max_len].rstrip() + "..."

    start = max(0, first_pos - max_len // 3)
    end = min(len(text), start + max_len)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix

def _tie_break_key(doc: Document, matched_terms: set[str], score: float) -> tuple:
    """Deterministic tie-breaking: higher score -> title hits -> newer date -> smaller doc_id."""
    title_hits = sum(1 for t in doc.title_tokens if t in matched_terms)
    return (-round(score, 8), -title_hits, str(doc.doc_id))

class InvertedIndex:
    """Inverted index mapping each term to {doc_id: term_frequency}."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents: dict[str, Document] = {doc.doc_id: doc for doc in documents}
        self.doc_order: list[str] = [doc.doc_id for doc in documents]
        self.N: int = len(documents)
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.df: dict[str, int] = {}
        self.doc_lengths: dict[str, int] = {}

        total_len = 0
        for doc in documents:
            self.doc_lengths[doc.doc_id] = len(doc.tokens)
            total_len += len(doc.tokens)
            counts = Counter(doc.tokens)
            for term, tf in counts.items():
                self.postings[term][doc.doc_id] = tf

        self.df = {term: len(docs) for term, docs in self.postings.items()}
        self.avg_doc_length: float = total_len / self.N if self.N > 0 else 0.0

    def get_postings(self, term: str) -> set[str]:
        """Return set of doc_ids containing `term`."""
        return set(self.postings.get(term, {}).keys())

class BooleanRetriever:
    """Boolean Retrieval supporting AND, OR, NOT, and parentheses."""

    _TOKEN_RE = re.compile(r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+", re.IGNORECASE)
    _PRECEDENCE = {"NOT": 3, "AND": 2, "OR": 1}

    def __init__(self, index: InvertedIndex, preprocessor: TextPreprocessor) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.all_docs: set[str] = set(index.documents.keys())

    def _tokenize_boolean_query(self, query: str) -> list[str]:
        raw_tokens = self._TOKEN_RE.findall(query.strip())
        normalized: list[str] = []
        for tok in raw_tokens:
            upper = tok.upper()
            if upper in ("AND", "OR", "NOT", "(", ")"):
                normalized.append(upper)
            else:
                terms = self.preprocessor.preprocess(tok)
                for idx, term in enumerate(terms):
                    if idx > 0:
                        normalized.append("AND")
                    normalized.append(term)

        with_implicit: list[str] = []
        for tok in normalized:
            if with_implicit:
                prev = with_implicit[-1]
                prev_is_operand = prev not in ("AND", "OR", "NOT", "(")
                curr_is_operand_or_not_or_open = tok not in ("AND", "OR", ")")
                if prev_is_operand and curr_is_operand_or_not_or_open:
                    with_implicit.append("AND")
            with_implicit.append(tok)
        return with_implicit

    def _to_postfix(self, tokens: list[str]) -> list[str]:
        output: list[str] = []
        ops: list[str] = []
        for tok in tokens:
            if tok in self._PRECEDENCE:
                while (
                    ops
                    and ops[-1] != "("
                    and (
                        self._PRECEDENCE[ops[-1]] > self._PRECEDENCE[tok]
                        or (self._PRECEDENCE[ops[-1]] == self._PRECEDENCE[tok] and tok != "NOT")
                    )
                ):
                    output.append(ops.pop())
                ops.append(tok)
            elif tok == "(":
                ops.append(tok)
            elif tok == ")":
                while ops and ops[-1] != "(":
                    output.append(ops.pop())
                if ops and ops[-1] == "(":
                    ops.pop()
            else:
                output.append(tok)
        while ops:
            op = ops.pop()
            if op != "(":
                output.append(op)
        return output

    def search(self, query: str, top_k: int = 10) -> tuple[list[SearchResult], dict[str, object]]:
        """Evaluate Boolean query and return ranked matching documents."""
        tokens = self._tokenize_boolean_query(query)
        if not tokens:
            return [], {"boolean_tokens": [], "postfix": [], "total_matched": 0}

        postfix = self._to_postfix(tokens)
        stack: list[set[str]] = []
        positive_terms: list[str] = []

        for idx, tok in enumerate(postfix):
            if tok == "NOT":
                operand = stack.pop() if stack else set()
                stack.append(self.all_docs - operand)
            elif tok == "AND":
                right = stack.pop() if stack else set()
                left = stack.pop() if stack else set()
                stack.append(left & right)
            elif tok == "OR":
                right = stack.pop() if stack else set()
                left = stack.pop() if stack else set()
                stack.append(left | right)
            else:
                stack.append(self.index.get_postings(tok))
                is_negated = idx + 1 < len(postfix) and postfix[idx + 1] == "NOT"
                if not is_negated:
                    positive_terms.append(tok)

        matched_ids = stack[-1] if stack else set()
        scored: list[tuple[Document, float, list[str]]] = []
        pos_set = set(positive_terms)

        for doc_id in matched_ids:
            doc = self.index.documents[doc_id]
            doc_terms = set(doc.tokens)
            hits = sorted(pos_set & doc_terms)
            score = float(len(hits)) if positive_terms else 1.0
            scored.append((doc, score, hits))

        scored.sort(key=lambda item: _tie_break_key(item[0], set(item[2]), item[1]))
        results: list[SearchResult] = []
        for rank, (doc, score, hits) in enumerate(scored[:top_k], start=1):
            results.append(
                SearchResult(
                    rank=rank,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    score=score,
                    date=doc.date,
                    category=doc.category,
                    source=doc.source,
                    url=doc.url,
                    image=doc.image,
                    snippet=build_snippet(doc.content, hits or positive_terms),
                    content=doc.content,
                    matched_terms=hits,
                    term_breakdown={t: {"matched": 1.0} for t in hits},
                )
            )

        meta = {
            "boolean_tokens": tokens,
            "postfix": postfix,
            "positive_terms": positive_terms,
            "total_matched": len(matched_ids),
        }
        return results, meta

class VSMRetriever:
    """Vector Space Model using explicit TF-IDF weighting and Cosine Similarity."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: TextPreprocessor,
        tf_mode: str = "log",
        idf_mode: str = "standard",
    ) -> None:
        if tf_mode not in ("log", "raw"):
            raise ValueError("tf_mode must be 'log' or 'raw'")
        if idf_mode not in ("standard", "smooth"):
            raise ValueError("idf_mode must be 'standard' or 'smooth'")

        self.index = index
        self.preprocessor = preprocessor
        self.tf_mode = tf_mode
        self.idf_mode = idf_mode

        self.idf: dict[str, float] = {}
        self.doc_vectors: dict[str, dict[str, float]] = {doc_id: {} for doc_id in index.documents}
        self.doc_norms: dict[str, float] = {}
        self._build_tfidf_matrix()

    def _compute_tf(self, raw_tf: int) -> float:
        if raw_tf <= 0:
            return 0.0
        if self.tf_mode == "raw":
            return float(raw_tf)
        return 1.0 + math.log10(raw_tf)

    def _compute_idf(self, df: int) -> float:
        n = self.index.N
        if n == 0 or df == 0:
            return 0.0
        if self.idf_mode == "smooth":
            return math.log10((n + 1) / (df + 1)) + 1.0
        return math.log10(n / df)

    def _build_tfidf_matrix(self) -> None:
        for term, df in self.index.df.items():
            idf_val = self._compute_idf(df)
            self.idf[term] = idf_val
            for doc_id, raw_tf in self.index.postings[term].items():
                weight = self._compute_tf(raw_tf) * idf_val
                if weight > 0:
                    self.doc_vectors[doc_id][term] = weight

        for doc_id, vec in self.doc_vectors.items():
            self.doc_norms[doc_id] = math.sqrt(sum(w * w for w in vec.values()))

    def search(self, query: str, top_k: int = 10) -> tuple[list[SearchResult], dict[str, object]]:
        """Rank documents by Cosine Similarity between TF-IDF query and document vectors."""
        q_tokens = self.preprocessor.preprocess(query)
        if not q_tokens:
            return [], {"query_terms": [], "query_weights": {}, "total_candidates": 0}

        q_counts = Counter(q_tokens)
        q_weights: dict[str, float] = {}
        for term, raw_tf in q_counts.items():
            if term in self.idf:
                w = self._compute_tf(raw_tf) * self.idf[term]
                if w > 0:
                    q_weights[term] = w

        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        if q_norm == 0.0:
            return [], {"query_terms": q_tokens, "query_weights": q_weights, "total_candidates": 0}

        candidate_ids: set[str] = set()
        for term in q_weights:
            candidate_ids.update(self.index.get_postings(term))

        scored: list[tuple[Document, float, list[str], dict[str, dict[str, float]]]] = []
        for doc_id in candidate_ids:
            d_norm = self.doc_norms.get(doc_id, 0.0)
            if d_norm == 0.0:
                continue

            d_vec = self.doc_vectors[doc_id]
            dot_product = 0.0
            breakdown: dict[str, dict[str, float]] = {}
            matched: list[str] = []

            for term, w_tq in q_weights.items():
                w_td = d_vec.get(term, 0.0)
                if w_td > 0.0:
                    dot_product += w_tq * w_td
                    matched.append(term)
                    breakdown[term] = {
                        "raw_tf_d": float(self.index.postings[term][doc_id]),
                        "idf": round(self.idf[term], 6),
                        "w_td": round(w_td, 6),
                        "w_tq": round(w_tq, 6),
                        "dot_contrib": round(w_tq * w_td, 6),
                    }

            cosine = dot_product / (q_norm * d_norm)
            if cosine > 0.0:
                scored.append((self.index.documents[doc_id], cosine, matched, breakdown))

        scored.sort(key=lambda item: _tie_break_key(item[0], set(item[2]), item[1]))
        results: list[SearchResult] = []
        for rank, (doc, score, matched, breakdown) in enumerate(scored[:top_k], start=1):
            results.append(
                SearchResult(
                    rank=rank,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    score=score,
                    date=doc.date,
                    category=doc.category,
                    source=doc.source,
                    url=doc.url,
                    image=doc.image,
                    snippet=build_snippet(doc.content, matched or q_tokens),
                    content=doc.content,
                    matched_terms=matched,
                    term_breakdown=breakdown,
                )
            )

        meta = {
            "query_terms": q_tokens,
            "query_weights": {t: round(w, 6) for t, w in q_weights.items()},
            "query_norm": round(q_norm, 6),
            "total_candidates": len(scored),
        }
        return results, meta

class BM25Retriever:
    """Okapi BM25 ranking model for comparison against VSM."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: TextPreprocessor,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.k1 = k1
        self.b = b
        self.idf: dict[str, float] = {}
        for term, df in index.df.items():
            self.idf[term] = math.log((index.N - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 10) -> tuple[list[SearchResult], dict[str, object]]:
        """Rank documents using Okapi BM25."""
        q_tokens = self.preprocessor.preprocess(query)
        if not q_tokens:
            return [], {"query_terms": [], "total_candidates": 0}

        q_unique = list(dict.fromkeys(q_tokens))
        candidate_ids: set[str] = set()
        for term in q_unique:
            candidate_ids.update(self.index.get_postings(term))

        avgdl = self.index.avg_doc_length or 1.0
        scored: list[tuple[Document, float, list[str], dict[str, dict[str, float]]]] = []

        for doc_id in candidate_ids:
            dl = self.index.doc_lengths[doc_id]
            total_score = 0.0
            matched: list[str] = []
            breakdown: dict[str, dict[str, float]] = {}

            for term in q_unique:
                tf = self.index.postings.get(term, {}).get(doc_id, 0)
                if tf == 0:
                    continue
                idf_val = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                term_score = idf_val * ((tf * (self.k1 + 1.0)) / denom)
                total_score += term_score
                matched.append(term)
                breakdown[term] = {
                    "raw_tf_d": float(tf),
                    "idf": round(idf_val, 6),
                    "bm25_contrib": round(term_score, 6),
                }

            if total_score > 0.0:
                scored.append((self.index.documents[doc_id], total_score, matched, breakdown))

        scored.sort(key=lambda item: _tie_break_key(item[0], set(item[2]), item[1]))
        results: list[SearchResult] = []
        for rank, (doc, score, matched, breakdown) in enumerate(scored[:top_k], start=1):
            results.append(
                SearchResult(
                    rank=rank,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    score=score,
                    date=doc.date,
                    category=doc.category,
                    source=doc.source,
                    url=doc.url,
                    image=doc.image,
                    snippet=build_snippet(doc.content, matched or q_tokens),
                    content=doc.content,
                    matched_terms=matched,
                    term_breakdown=breakdown,
                )
            )

        meta = {
            "query_terms": q_tokens,
            "k1": self.k1,
            "b": self.b,
            "avg_doc_length": round(avgdl, 2),
            "total_candidates": len(scored),
        }
        return results, meta
