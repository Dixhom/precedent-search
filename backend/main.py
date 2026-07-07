import os
import gc
import sys
import numpy as np
import torch
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session
from transformers import AutoTokenizer, AutoModel

# Add parent directory to path so we can import database and models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.database import get_db, engine, Base
from backend.models import Precedent

app = FastAPI(title="Legal Search API")

# Add CORS Middleware to allow requests from the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the background directory to serve legal.png
background_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/background"))
app.mount("/background", StaticFiles(directory=background_dir), name="background")

# Path configuration
EMBEDDING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/embedding_model"))

# Global variables for loaded embeddings
embeddings_cache = {}
filenames = []

@app.on_event("startup")
def startup_event():
    global filenames, embeddings_cache
    print("Loading vector database and filenames...")
    filenames_path = os.path.join(EMBEDDING_DIR, "filenames.npy")
    if not os.path.exists(filenames_path):
        print(f"Error: {filenames_path} not found!")
        return

    filenames = np.load(filenames_path, allow_pickle=True)
    # Convert numpy string array to a python list of strings
    filenames = [str(f) for f in filenames]

    # Preload the three vector matrices into memory
    for model_key in ["ruri-large", "bge-m3", "multilingual-e5-large"]:
        vec_path = os.path.join(EMBEDDING_DIR, f"vectors_{model_key}.npy")
        if os.path.exists(vec_path):
            embeddings_cache[model_key] = np.load(vec_path)
            print(f"Loaded vectors for {model_key}: {embeddings_cache[model_key].shape}")
        else:
            print(f"Warning: {vec_path} not found!")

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
    # Retrieve all precedents from database
    precedents = db.query(Precedent.id, Precedent.title).all()
    # Return them with default similarity score 0
    return [{"id": p.id, "title": p.title, "score": 0.0} for p in precedents]

@app.get("/api/precedents/{id}/content")
def get_precedent_content(id: int, db: Session = Depends(get_db)):
    precedent = db.query(Precedent).filter(Precedent.id == id).first()
    if not precedent:
        raise HTTPException(status_code=404, detail="Precedent not found")
    
    if not os.path.exists(precedent.file_path):
        raise HTTPException(status_code=404, detail="Precedent file not found on disk")
        
    try:
        with open(precedent.file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return {"title": precedent.title, "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file: {str(e)}")

@app.post("/api/search")
def search_precedents(req: SearchRequest, db: Session = Depends(get_db)):
    if req.model not in ["ruri-large", "bge-m3", "multilingual-e5-large"]:
        raise HTTPException(status_code=400, detail="Invalid model name")
        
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

    # Retrieve all precedents from DB
    precedents = db.query(Precedent.id, Precedent.title).all()

    # Match scores
    results = []
    for p in precedents:
        score = score_map.get(p.title, 0.0)
        results.append({
            "id": p.id,
            "title": p.title,
            "score": score
        })

    # Sort descending by score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results
