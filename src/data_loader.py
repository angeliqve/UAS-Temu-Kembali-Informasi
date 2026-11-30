"""Flexible CSV loader and index persistence helpers for Indonesian news datasets."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from .ir_models import Document, InvertedIndex
from .preprocessing import TextPreprocessor

_TITLE_CANDIDATES = ("title", "judul", "headline")
_CONTENT_CANDIDATES = ("content", "text", "isi", "article", "body", "berita", "deskripsi")
_ID_CANDIDATES = ("doc_id", "id", "article_id", "news_id")
_DATE_CANDIDATES = ("date", "tanggal", "waktu", "published_at", "pub_date", "created_at")
_CATEGORY_CANDIDATES = ("category", "kategori", "tag1", "topic", "topik", "section", "label")
_SOURCE_CANDIDATES = ("source", "sumber", "publisher", "media")
_URL_CANDIDATES = ("url", "link", "href")
_IMAGE_CANDIDATES = ("image", "image_url", "thumbnail", "img", "gambar")

def _pick_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.lower().strip(): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None

def load_news_dataframe(
    csv_path: str | Path,
    max_docs: int | None = None,
    min_content_chars: int = 80,
) -> pd.DataFrame:
    """Load and standardize a news CSV or Parquet dataset."""
    path_obj = Path(csv_path)
    if path_obj.suffix.lower() == ".parquet":
        df = pd.read_parquet(path_obj)
    else:
        header_cols = list(pd.read_csv(path_obj, nrows=0).columns)
        use_cols = [c for c in header_cols if c.lower().strip() != "embedding"]
        df = pd.read_csv(path_obj, usecols=use_cols)
    cols = list(df.columns)

    title_col = _pick_column(cols, _TITLE_CANDIDATES)
    content_col = _pick_column(cols, _CONTENT_CANDIDATES)
    if content_col is None:
        raise ValueError(
            f"Could not find content column in {cols}. Expected one of {_CONTENT_CANDIDATES}."
        )

    id_col = _pick_column(cols, _ID_CANDIDATES)
    date_col = _pick_column(cols, _DATE_CANDIDATES)
    cat_col = _pick_column(cols, _CATEGORY_CANDIDATES)
    src_col = _pick_column(cols, _SOURCE_CANDIDATES)
    url_col = _pick_column(cols, _URL_CANDIDATES)
    img_col = _pick_column(cols, _IMAGE_CANDIDATES)

    out = pd.DataFrame()
    out["doc_id"] = (
        df[id_col].astype(str) if id_col else pd.Series([f"DOC-{i+1:04d}" for i in range(len(df))])
    )
    out["title"] = df[title_col].fillna("").astype(str) if title_col else ""
    out["content"] = df[content_col].fillna("").astype(str)
    out["date"] = df[date_col].fillna("").astype(str) if date_col else ""
    out["category"] = df[cat_col].fillna("").astype(str) if cat_col else ""
    out["source"] = df[src_col].fillna("").astype(str) if src_col else ""
    out["url"] = df[url_col].fillna("").astype(str) if url_col else ""
    out["image"] = df[img_col].fillna("").astype(str) if img_col else ""

    out["content"] = out["content"].str.strip()
    out["title"] = out["title"].str.strip()
    out = out[out["content"].str.len() >= min_content_chars]
    out = out.drop_duplicates(subset=["content"]).reset_index(drop=True)

    if max_docs is not None and len(out) > max_docs:
        out = out.sample(n=max_docs, random_state=42).reset_index(drop=True)

    if out["doc_id"].duplicated().any():
        out["doc_id"] = [f"DOC-{i+1:04d}" for i in range(len(out))]

    return out

def build_documents_and_index(
    df: pd.DataFrame,
    preprocessor: TextPreprocessor,
) -> tuple[list[Document], InvertedIndex]:
    """Preprocess title+content for every row and construct an InvertedIndex."""
    documents: list[Document] = []
    for row in df.itertuples(index=False):
        combined = f"{row.title} {row.content}".strip()
        tokens = preprocessor.preprocess(combined)
        title_tokens = preprocessor.preprocess(row.title)
        documents.append(
            Document(
                doc_id=str(row.doc_id),
                title=str(row.title) or f"Dokumen {row.doc_id}",
                content=str(row.content),
                date=str(row.date),
                category=str(row.category),
                source=str(row.source),
                url=str(row.url),
                image=str(getattr(row, "image", "")),
                tokens=tokens,
                title_tokens=title_tokens,
            )
        )
    index = InvertedIndex(documents)
    return documents, index

def save_index_bundle(bundle: dict[str, Any], path: str | Path) -> None:
    """Persist preprocessed documents and index to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as f:
        pickle.dump(bundle, f)

def load_index_bundle(path: str | Path) -> dict[str, Any]:
    """Load persisted documents and index from disk."""
    with Path(path).open("rb") as f:
        return pickle.load(f)
