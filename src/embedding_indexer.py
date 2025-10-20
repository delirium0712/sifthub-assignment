#!/usr/bin/env python3
"""
Embedding Indexer
Creates FAISS indexes for multiple embedding models for efficient similarity search.

This module:
- Loads pre-chunked document data
- Generates embeddings using sentence-transformers models
- Builds FAISS indexes for fast retrieval
- Saves indexes and mappings for later use
"""

import json
import sys
import pickle
from pathlib import Path
from typing import List, Dict
import numpy as np
import os

# Disable parallelism for stability
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import faiss
from sentence_transformers import SentenceTransformer


# Embedding models configuration
MODELS = {
    "bge_large": {
        "name": "BAAI/bge-large-en-v1.5",
        "dimensions": 1024,
        "normalize_embeddings": True
    },
    "bge_base": {
        "name": "BAAI/bge-base-en-v1.5",
        "dimensions": 768,
        "normalize_embeddings": True
    },
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dimensions": 384,
        "normalize_embeddings": True
    },
    "gte_large": {
        "name": "thenlper/gte-large",
        "dimensions": 1024,
        "normalize_embeddings": False
    },
    "e5_large": {
        "name": "intfloat/e5-large-v2",
        "dimensions": 1024,
        "normalize_embeddings": True
    }
}


def load_chunks(chunks_path: str) -> List[Dict]:
    """Load chunks from JSON file"""
    with open(chunks_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['chunks']


def load_model(model_config: Dict) -> SentenceTransformer:
    """Load SentenceTransformer model"""
    print(f"  Loading model: {model_config['name']}")
    model = SentenceTransformer(model_config['name'], device='cpu')
    model.eval()  # Set to evaluation mode
    return model


def generate_embeddings(texts: List[str], model: SentenceTransformer, normalize: bool) -> np.ndarray:
    """Generate embeddings - NO TQDM, NO BATCH PARALLELISM"""
    print(f"  Generating embeddings for {len(texts)} chunks...")
    
    # Process one at a time to avoid segfault
    embeddings_list = []
    for i, text in enumerate(texts):
        if i % 10 == 0:
            print(f"    Progress: {i}/{len(texts)}", flush=True)
        
        emb = model.encode(
            [text],
            show_progress_bar=False,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            batch_size=1
        )
        embeddings_list.append(emb[0])
    
    print(f"    Progress: {len(texts)}/{len(texts)} ✅")
    return np.array(embeddings_list)


def create_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Create FAISS index"""
    dimension = embeddings.shape[1]
    print(f"  Creating FAISS index (dimension={dimension})...")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype('float32'))
    print(f"  ✅ Index created with {index.ntotal} vectors")
    return index


def save_index(index: faiss.Index, chunk_ids: List[str], model_key: str, indexes_dir: Path):
    """Save FAISS index and mappings"""
    model_dir = indexes_dir / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    
    faiss.write_index(index, str(model_dir / "faiss_index.bin"))
    with open(model_dir / "chunk_mapping.pkl", 'wb') as f:
        pickle.dump(chunk_ids, f)
    with open(model_dir / "model_config.json", 'w') as f:
        json.dump(MODELS[model_key], f, indent=2)
    print(f"  ✅ Saved to {model_dir}")


def build_index_for_model(chunks: List[Dict], model_key: str, model_config: Dict, indexes_dir: Path):
    """Build complete index for one model"""
    print(f"\n{'='*60}")
    print(f"🔨 {model_key}: {model_config['name']}")
    print(f"{'='*60}")
    
    model = load_model(model_config)
    chunk_texts = [chunk['content'] for chunk in chunks]
    chunk_ids = [chunk['chunk_id'] for chunk in chunks]
    
    embeddings = generate_embeddings(chunk_texts, model, model_config["normalize_embeddings"])
    index = create_faiss_index(embeddings)
    save_index(index, chunk_ids, model_key, indexes_dir)
    
    print(f"✅ {model_key} complete\n")
    
    # Explicit cleanup
    del model
    del embeddings
    import gc
    gc.collect()
    
    return index


def main():
    """Main execution"""
    base_dir = Path(__file__).parent.parent
    chunks_path = base_dir / "data" / "chunks.json"
    indexes_dir = base_dir / "indexes"
    
    if not chunks_path.exists():
        print(f"❌ Error: Chunks file not found at {chunks_path}")
        sys.exit(1)
    
    print("📖 Loading chunks...")
    chunks = load_chunks(str(chunks_path))
    print(f"Loaded {len(chunks)} chunks\n")
    
    # Build indexes
    success_count = 0
    for model_key, model_config in MODELS.items():
        try:
            build_index_for_model(chunks, model_key, model_config, indexes_dir)
            success_count += 1
        except Exception as e:
            print(f"❌ {model_key} failed: {e}\n")
            import traceback
            traceback.print_exc()
    
    print("="*60)
    print(f"✅ Successfully indexed {success_count}/{len(MODELS)} models")
    print("="*60)


if __name__ == "__main__":
    main()
