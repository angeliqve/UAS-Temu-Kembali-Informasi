"""Evaluate Boolean, VSM (TF-IDF + Cosine), and BM25 on test queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import load_index_bundle
from src.evaluation import evaluate_queries
from src.ir_models import BM25Retriever, BooleanRetriever, VSMRetriever
from src.preprocessing import TextPreprocessor

def load_judgments(csv_path: Path) -> dict[str, set[str]]:
    df = pd.read_csv(csv_path)
    judgments: dict[str, set[str]] = {}
    for row in df.itertuples(index=False):
        qid = str(row.query_id)
        if int(row.relevant) == 1:
            judgments.setdefault(qid, set()).add(str(row.doc_id))
    return judgments

def export_pooling_sheet(
    queries: list[dict[str, str]],
    retrievers: dict[str, object],
    output_path: Path,
    pool_k: int = 10,
) -> None:
    """Export pooled Top-k candidates from all models for manual relevance annotation."""
    rows: list[dict[str, object]] = []
    for q in queries:
        qid = str(q["query_id"])
        qtext = q["query"]
        seen: set[str] = set()
        for model_name, retriever in retrievers.items():
            results, _ = retriever.search(qtext, top_k=pool_k)
            for res in results:
                if res.doc_id not in seen:
                    seen.add(res.doc_id)
                    rows.append(
                        {
                            "query_id": qid,
                            "query": qtext,
                            "doc_id": res.doc_id,
                            "title": res.title,
                            "snippet": res.snippet,
                            "first_seen_in": model_name,
                            "relevant": "",
                        }
                    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Pooling sheet exported to {output_path} ({len(rows)} rows).")
    print("Fill the 'relevant' column with 1 or 0, then re-run without --export-pool.")

def main() -> None:
    parser = argparse.ArgumentParser(description="Run IR evaluation (P@5, P@10, R@10, MAP, MRR).")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "index_bundle.pkl",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT_DIR / "eval" / "queries_sample.json",
    )
    parser.add_argument(
        "--judgments",
        type=Path,
        default=ROOT_DIR / "eval" / "relevance_judgments.csv",
    )
    parser.add_argument(
        "--export-pool",
        action="store_true",
        help="Generate a pooling CSV for manual relevance judgment annotation.",
    )
    args = parser.parse_args()

    bundle = load_index_bundle(args.bundle)
    index = bundle["index"]
    preprocessor = TextPreprocessor(use_stopword=True, use_stemming=bundle.get("use_stemming", True))

    retrievers = {
        "Boolean": BooleanRetriever(index, preprocessor),
        "VSM_TFIDF": VSMRetriever(index, preprocessor),
        "BM25": BM25Retriever(index, preprocessor),
    }

    with args.queries.open("r", encoding="utf-8") as f:
        queries = json.load(f)

    if args.export_pool:
        export_pooling_sheet(queries, retrievers, ROOT_DIR / "eval" / "pooling_to_label.csv")
        return

    if not args.judgments.exists():
        raise FileNotFoundError(
            f"Judgments file not found at '{args.judgments}'. "
            "Run with --export-pool first, label 'relevant' (1/0), and save as eval/relevance_judgments.csv."
        )

    judgments = load_judgments(args.judgments)
    out_dir = ROOT_DIR / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    for name, retriever in retrievers.items():
        report = evaluate_queries(
            queries,
            judgments,
            lambda q, k, r=retriever: [res.doc_id for res in r.search(q, top_k=k)[0]],
            eval_depth=10,
        )
        summary = {"Model": name, **report["summary"]}
        summary_rows.append(summary)
        pd.DataFrame(report["per_query"]).to_csv(out_dir / f"{name.lower()}_per_query.csv", index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "model_comparison.csv", index=False)
    print("\n=== Model Comparison Summary ===")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
