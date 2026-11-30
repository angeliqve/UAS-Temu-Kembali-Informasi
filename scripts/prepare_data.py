"""Prepare Indonesian news dataset: clean, sample, preprocess, and build inverted index cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import (
    build_documents_and_index,
    load_news_dataframe,
    save_index_bundle,
)
from src.preprocessing import TextPreprocessor

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare news dataset and build IR index.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT_DIR / "data" / "raw" / "indonesia_news_2024.csv",
        help="Path to raw Kaggle CSV file.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=1000,
        help="Maximum number of documents to index (must be >= 100).",
    )
    parser.add_argument(
        "--no-stem",
        action="store_true",
        help="Disable Sastrawi stemming (useful for preprocessing ablation experiment).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "data" / "processed",
        help="Directory for cleaned CSV and index bundle.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{args.input}'. "
            "Download from Kaggle and place the CSV in data/raw/ or pass --input <path>."
        )

    print(f"[1/4] Loading dataset from {args.input}...")
    df = load_news_dataframe(args.input, max_docs=args.max_docs)
    if len(df) < 100:
        raise ValueError(f"Dataset has only {len(df)} documents after cleaning; minimum is 100.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean_csv = args.output_dir / "news_clean.csv"
    df.to_csv(clean_csv, index=False)
    print(f"[2/4] Saved {len(df)} cleaned documents to {clean_csv}")

    preprocessor = TextPreprocessor(use_stopword=True, use_stemming=not args.no_stem)
    print(f"[3/4] Preprocessing & indexing (stemming={'ON' if not args.no_stem else 'OFF'})...")
    documents, index = build_documents_and_index(df, preprocessor)

    bundle = {
        "documents": documents,
        "index": index,
        "use_stemming": not args.no_stem,
    }
    bundle_name = "index_bundle.pkl" if not args.no_stem else "index_bundle_nostem.pkl"
    bundle_path = args.output_dir / bundle_name
    save_index_bundle(bundle, bundle_path)

    print(f"[4/4] Index saved to {bundle_path}")
    print(f"      Total Docs (N)       : {index.N}")
    print(f"      Vocabulary Size (|V|): {len(index.df)}")
    print(f"      Avg Doc Length       : {index.avg_doc_length:.2f} tokens")

    sample_doc = documents[0]
    trace = preprocessor.preprocess_with_trace(f"{sample_doc.title} {sample_doc.content}"[:300])
    print("\n--- Sample Preprocessing Trace (Doc #1, first 300 chars) ---")
    print("Raw         :", trace["raw"])
    print("Normalized  :", trace["normalized"])
    print("Case-folded :", trace["case_folded"])
    print("Tokens      :", trace["tokens"][:15])
    print("No Stopwords:", trace["no_stopwords"][:15])
    print("Stemmed     :", trace["stemmed"][:15])

if __name__ == "__main__":
    main()
