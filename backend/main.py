"""FastAPI backend for Indonesia News Retrieval System."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests

from src.data_loader import load_index_bundle
from src.ir_models import BM25Retriever, BooleanRetriever, VSMRetriever
from src.preprocessing import TextPreprocessor

app = FastAPI(
    title="NewsIR API",
    description="Indonesia News Retrieval System — Boolean, VSM TF-IDF, BM25",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def _get_bundle_path() -> Path:
    candidates = [
        ROOT_DIR / "data" / "processed" / "index_bundle.pkl",
        Path("data/processed/index_bundle.pkl"),
        Path(__file__).resolve().parent.parent / "data" / "processed" / "index_bundle.pkl",
        Path("/var/task/data/processed/index_bundle.pkl"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

def _load_engine():
    bundle_path = _get_bundle_path()
    if not bundle_path.exists():
        raise RuntimeError(
            f"Index not found at {bundle_path}. "
            "Run: python scripts/prepare_data.py --input data/raw/final_merge_dataset.csv --max-docs 1000"
        )
    bundle = load_index_bundle(bundle_path)
    index = bundle["index"]
    prep = TextPreprocessor(use_stopword=True, use_stemming=bundle.get("use_stemming", True))
    return {
        "index": index,
        "preprocessor": prep,
        "vsm": VSMRetriever(index, prep),
        "bm25": BM25Retriever(index, prep),
        "boolean": BooleanRetriever(index, prep),
    }

engine: dict = {}

def get_engine() -> dict:
    global engine
    if not engine:
        engine = _load_engine()
    return engine

@app.on_event("startup")
def startup():
    eng = get_engine()
    print(f"✅ Index loaded — N={eng['index'].N}, |V|={len(eng['index'].df)}")

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    method: Literal["vsm", "bm25", "boolean"] = "vsm"
    top_k: Literal[5, 10] = 10

class TermBreakdown(BaseModel):
    term: str
    details: dict

class SearchResultItem(BaseModel):
    rank: int
    doc_id: str
    title: str
    score: float
    date: str
    category: str
    source: str
    url: str
    image: str = ""
    snippet: str
    matched_terms: list[str]
    term_breakdown: dict

class SearchResponse(BaseModel):
    query: str
    method: str
    total_results: int
    query_tokens: list[str]
    meta: dict
    results: list[SearchResultItem]

class HeadlineItem(BaseModel):
    doc_id: str
    title: str
    snippet: str
    date: str
    category: str
    source: str
    url: str
    image: str = ""

class StatsResponse(BaseModel):
    total_docs: int
    vocabulary_size: int
    avg_doc_length: float

api_router = APIRouter()

@api_router.get("/health", tags=["Info"])
def health():
    return {"status": "ok"}

@api_router.get("/image-proxy", tags=["News"])
def proxy_image(url: str = Query(...)):
    if not url.startswith("http"):
        raise HTTPException(400, "Invalid image URL")
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
        }
        resp = requests.get(url, headers=headers, timeout=5)
        content_type = resp.headers.get("content-type", "image/jpeg")
        return Response(content=resp.content, media_type=content_type, headers={"Cache-Control": "public, max-age=86400"})
    except Exception:
        raise HTTPException(404, "Image unreachable")

@api_router.get("/stats", response_model=StatsResponse, tags=["Info"])
def get_stats():
    idx = get_engine()["index"]
    return StatsResponse(
        total_docs=idx.N,
        vocabulary_size=len(idx.df),
        avg_doc_length=round(idx.avg_doc_length, 2),
    )

@api_router.get("/headlines", response_model=list[HeadlineItem], tags=["News"])
def get_headlines(limit: int = Query(default=20, ge=1, le=50)):
    idx = get_engine()["index"]
    all_docs = list(idx.documents.values())
    
    trusted_cdns = ("suara.com", "detik.net.id", "okezone.com")
    with_good_img = [d for d in all_docs if any(c in d.image for c in trusted_cdns)]
    others = [d for d in all_docs if d not in with_good_img]
    sorted_docs = (with_good_img + others)[:limit]
    
    return [
        HeadlineItem(
            doc_id=d.doc_id,
            title=d.title or "(Tanpa Judul)",
            snippet=(d.content[:220] + "...") if len(d.content) > 220 else d.content,
            date=d.date,
            category=d.category,
            source=d.source,
            url=d.url,
            image=d.image,
        )
        for d in sorted_docs
    ]

@api_router.post("/search", response_model=SearchResponse, tags=["Search"])
def search(req: SearchRequest):
    eng = get_engine()

    retriever_key = req.method.lower()
    if retriever_key not in ("vsm", "bm25", "boolean"):
        raise HTTPException(400, "method must be vsm | bm25 | boolean")

    retriever = eng[retriever_key]
    results, meta = retriever.search(req.query, top_k=req.top_k)
    prep: TextPreprocessor = eng["preprocessor"]
    q_tokens = meta.get("query_terms", prep.preprocess(req.query))

    return SearchResponse(
        query=req.query,
        method=req.method,
        total_results=len(results),
        query_tokens=q_tokens,
        meta={k: v for k, v in meta.items() if k not in ("query_terms",)},
        results=[
            SearchResultItem(
                rank=r.rank,
                doc_id=r.doc_id,
                title=r.title,
                score=round(r.score, 6),
                date=r.date,
                category=r.category,
                source=r.source,
                url=r.url,
                image=r.image,
                snippet=r.snippet,
                matched_terms=r.matched_terms,
                term_breakdown=r.term_breakdown,
            )
            for r in results
        ],
    )

app.include_router(api_router, prefix="/api")
app.include_router(api_router)

@app.get("/", response_class=HTMLResponse, tags=["Frontend"])
def serve_root():
    for candidate in [
        ROOT_DIR / "public" / "index.html",
        ROOT_DIR / "frontend" / "index.html",
        Path("public/index.html"),
        Path("frontend/index.html"),
    ]:
        if candidate.exists():
            return FileResponse(str(candidate))
    return HTMLResponse("<h1>NewsIR API is running</h1>")

for f_dir in [ROOT_DIR / "public", ROOT_DIR / "frontend"]:
    if f_dir.exists():
        app.mount("/static", StaticFiles(directory=str(f_dir)), name="static_assets")
        break

@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
def debug_fallback(request: Request, full_path: str):
    return {
        "status": "debug_fallback",
        "full_path": full_path,
        "url_path": request.url.path,
        "query": str(request.query_params),
        "routes": [getattr(r, "path", str(r)) for r in app.routes if getattr(r, "path", None)]
    }
