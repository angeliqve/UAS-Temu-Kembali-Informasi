"""Unit tests for preprocessing, Boolean, VSM (TF-IDF + Cosine), BM25, and evaluation metrics."""

from __future__ import annotations

import math

from src.evaluation import average_precision, precision_at_k, recall_at_k, reciprocal_rank
from src.ir_models import BM25Retriever, BooleanRetriever, Document, InvertedIndex, VSMRetriever
from src.preprocessing import TextPreprocessor

def _build_toy_collection():
    prep = TextPreprocessor(use_stopword=True, use_stemming=False)
    raw_docs = [
        ("D1", "Harga Beras Naik", "Harga beras naik tajam akibat kemarau panjang."),
        ("D2", "Inflasi Pangan", "Inflasi pangan dipicu oleh kenaikan harga beras."),
        ("D3", "Timnas Sepak Bola", "Timnas Indonesia menang besar pada laga persahabatan."),
        ("D4", "Ekonomi Digital", "Ekonomi digital dan teknologi kecerdasan buatan berkembang."),
    ]
    docs = []
    for doc_id, title, content in raw_docs:
        docs.append(
            Document(
                doc_id=doc_id,
                title=title,
                content=content,
                tokens=prep.preprocess(f"{title} {content}"),
                title_tokens=prep.preprocess(title),
            )
        )
    return prep, InvertedIndex(docs)

def test_preprocessing_trace():
    prep = TextPreprocessor(use_stopword=True, use_stemming=False)
    trace = prep.preprocess_with_trace("<b>Harga</b> BERAS di Jakarta https://example.com 2024!")
    assert trace["normalized"] == "Harga BERAS di Jakarta"
    assert trace["case_folded"] == "harga beras di jakarta"
    assert "di" not in trace["no_stopwords"]
    assert trace["stemmed"] == ["harga", "beras", "jakarta"]

def test_boolean_and_or_not():
    prep, index = _build_toy_collection()
    retriever = BooleanRetriever(index, prep)

    res_and, _ = retriever.search("beras AND inflasi", top_k=5)
    assert [r.doc_id for r in res_and] == ["D2"]

    res_not, _ = retriever.search("beras NOT inflasi", top_k=5)
    assert [r.doc_id for r in res_not] == ["D1"]

    res_or, _ = retriever.search("timnas OR inflasi", top_k=5)
    assert {r.doc_id for r in res_or} == {"D2", "D3"}

def test_vsm_manual_cosine_validation():
    prep, index = _build_toy_collection()
    vsm = VSMRetriever(index, prep, tf_mode="raw", idf_mode="standard")

    results, _ = vsm.search("harga beras", top_k=5)
    assert len(results) == 2
    assert {r.doc_id for r in results} == {"D1", "D2"}
    for r in results:
        assert 0.0 < r.score <= 1.0 + 1e-9
    assert math.isclose(vsm.idf["beras"], math.log10(4 / 2), rel_tol=1e-6)

def test_bm25_ranking():
    prep, index = _build_toy_collection()
    bm25 = BM25Retriever(index, prep)
    results, _ = bm25.search("timnas indonesia", top_k=5)
    assert len(results) == 1
    assert results[0].doc_id == "D3"
    assert results[0].score > 0.0

def test_evaluation_metrics():
    retrieved = ["D1", "D3", "D2", "D4", "D5"]
    relevant = {"D1", "D2", "D6"}

    assert math.isclose(precision_at_k(retrieved, relevant, 5), 2 / 5)
    assert math.isclose(recall_at_k(retrieved, relevant, 5), 2 / 3)
    assert math.isclose(reciprocal_rank(retrieved, relevant), 1.0)
    assert math.isclose(average_precision(retrieved, relevant), (1.0 + 2.0 / 3.0) / 3.0)
