import os
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from transformers import AutoTokenizer, AutoModel

# Add parent directory to path so we can import database and models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database import get_db, engine, Base
from models import Precedent

app = FastAPI(title="Legal Search API")

# Add CORS Middleware to allow requests from the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def resolve_data_path(*parts: str) -> str:
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / Path(*parts),
        Path("/app/data") / Path(*parts),
        Path("/data") / Path(*parts),
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return str(candidates[0])


# Path configuration
EMBEDDING_DIR = resolve_data_path("embedding_model")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Global variables for loaded embeddings
embeddings_cache = {}
filenames = []
loaded_filenames = set()


def normalize_title(title: str) -> str:
    return str(title).replace("\r\n", "\n").strip()


def resolve_precedent_file_path(file_path: str) -> Path:
    candidate = Path(file_path)
    if candidate.exists():
        return candidate

    # Try file paths under the local data directory if the DB stored container paths
    if str(candidate).startswith("/app/data"):
        alt = DATA_DIR / Path(str(candidate).removeprefix("/app/data")).relative_to("/")
        if alt.exists():
            return alt

    if str(candidate).startswith("/data"):
        alt = DATA_DIR / Path(str(candidate).removeprefix("/data")).relative_to("/")
        if alt.exists():
            return alt

    # Also try matching with just the tail relative path to our data directory
    try:
        alt = DATA_DIR / candidate.relative_to(candidate.anchor)
        if alt.exists():
            return alt
    except Exception:
        pass

    return candidate

@app.on_event("startup")
def startup_event():
    global filenames, embeddings_cache
    print("Loading vector database and filenames...")
    filenames_path = os.path.join(EMBEDDING_DIR, "filenames.npy")
    if not os.path.exists(filenames_path):
        print(f"Error: {filenames_path} not found!")
        return

    filenames = np.load(filenames_path, allow_pickle=True)
    # Convert numpy string array to a python list of strings, and normalize line breaks
    filenames = [normalize_title(f) for f in filenames]
    loaded_filenames.update(filenames)

    # Preload the ruri-large vector matrix into memory
    for model_key in ["ruri-large"]:
        vec_path = os.path.join(EMBEDDING_DIR, f"vectors_{model_key}.npy")
        if os.path.exists(vec_path):
            embeddings_cache[model_key] = np.load(vec_path)
            print(f"Loaded vectors for {model_key}: {embeddings_cache[model_key].shape}")
        else:
            print(f"Warning: {vec_path} not found!")

# 👇 ここを追記：起動時にモデル（ruri-large）も強制的にダウンロード・ロードさせる
    try:
        print("Pre-loading transformer model (ruri-large)...")
        get_transformer_model("ruri-large")
        print("Transformer model loaded successfully!")
    except Exception as e:
        print(f"Error pre-loading model: {str(e)}")

# Hugging Face Model Cache
active_model = None
active_tokenizer = None
active_model_key = None

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def get_transformer_model(model_key: str):
    global active_model, active_tokenizer, active_model_key
    
    if active_model_key == model_key:
        return active_tokenizer, active_model

    # Free previous model from memory
    if active_model is not None:
        print(f"Unloading previous model: {active_model_key}")
        del active_model
        del active_tokenizer
        active_model = None
        active_tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Load new model
    model_id = f"cl-nagoya/{model_key}" if model_key == "ruri-large" else (
        "BAAI/bge-m3" if model_key == "bge-m3" else "intfloat/multilingual-e5-large"
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model {model_id} on {device}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device)
    model.eval()

    active_model = model
    active_tokenizer = tokenizer
    active_model_key = model_key
    return tokenizer, model

def encode_query(query_text: str, model_key: str):
    tokenizer, model = get_transformer_model(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # E5 model requires a prefix for query
    if model_key == "multilingual-e5-large":
        query_text = f"query: {query_text}"
        
    encoded_input = tokenizer([query_text], padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
    with torch.no_grad():
        model_output = model(**encoded_input)
    
    embedding = mean_pooling(model_output, encoded_input['attention_mask'])
    embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
    return embedding.cpu().numpy()[0]

class SearchRequest(BaseModel):
    query: str
    model: str

@app.get("/api/precedents")
def list_precedents(db: Session = Depends(get_db)):
    if loaded_filenames:
        precedents = db.query(Precedent.id, Precedent.title).all()
        precedent_map = {normalize_title(p.title): p.id for p in precedents}
        return [
            {"id": precedent_map[title], "title": title, "score": 0.0}
            for title in filenames
            if title in precedent_map
        ]

    precedents = db.query(Precedent.id, Precedent.title).all()
    return [{"id": p.id, "title": p.title, "score": 0.0} for p in precedents]

@app.get("/api/precedents/{id}/content")
def get_precedent_content(id: int, db: Session = Depends(get_db)):
    precedent = db.query(Precedent).filter(Precedent.id == id).first()
    if not precedent:
        raise HTTPException(status_code=404, detail="Precedent not found")
    
    actual_path = resolve_precedent_file_path(precedent.file_path)
    if not actual_path.exists():
        raise HTTPException(status_code=404, detail="Precedent file not found on disk")
        
    try:
        with open(actual_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return {"title": precedent.title, "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file: {str(e)}")

@app.post("/api/search")
def search_precedents(req: SearchRequest, db: Session = Depends(get_db)):
    if req.model != "ruri-large":
        raise HTTPException(status_code=400, detail="Only ruri-large embedding model is supported")
        
    if req.model not in embeddings_cache:
        raise HTTPException(status_code=500, detail=f"Embeddings for model {req.model} not loaded")

    # Encode query
    try:
        query_vector = encode_query(req.query, req.model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to encode query: {str(e)}")

    # Compute dot product (cosine similarity)
    all_embeddings = embeddings_cache[req.model]
    scores = np.dot(all_embeddings, query_vector)

    # Create mapping of filename -> score
    score_map = {fname: float(score) for fname, score in zip(filenames, scores)}

    # Retrieve only the precedents that are present in the loaded embedding filenames
    precedents = db.query(Precedent.id, Precedent.title).all()
    normalized_precedents = [(p.id, normalize_title(p.title)) for p in precedents]

    # Match scores
    results = []
    for precedent_id, title in normalized_precedents:
        if title not in loaded_filenames:
            continue
        score = score_map.get(title, 0.0)
        results.append({
            "id": precedent_id,
            "title": title,
            "score": score
        })

    # Sort descending by score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results
