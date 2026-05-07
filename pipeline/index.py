import os
import sys
import pickle
import numpy as np
import faiss
import logging

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.config import EMBEDDINGS_DATA_DIR, FAISS_INDEX_PATH, METADATA_PATH

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def build_index(model_type="insightface"):
    """
    Loads embeddings.npy and builds a FAISS IndexFlatIP.
    Saves the index to index/faiss_{model_type}.index and copies metadata to index/metadata_{model_type}.pkl.
    """
    emb_file = os.path.join(EMBEDDINGS_DATA_DIR, f"embeddings_{model_type}.npy")
    meta_file = os.path.join(EMBEDDINGS_DATA_DIR, f"metadata_{model_type}.pkl")
    
    if not os.path.exists(emb_file) or not os.path.exists(meta_file):
        logging.error(f"Embeddings or metadata not found for {model_type}. Run pipeline/embed.py first.")
        return
        
    logging.info("Loading embeddings matrix...")
    embeddings = np.load(emb_file)
    
    with open(meta_file, 'rb') as f:
        metadata = pickle.load(f)
        
    logging.info(f"Loaded {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}")
    
    # Requirement: Use FAISS IndexFlatIP 
    # (Since embeddings are L2 normalized in ArcFaceEmbedder, IP is equivalent to Cosine Similarity)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    
    # Optional sanity check to ensure normalization
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        logging.warning("Embeddings may not be perfectly L2-normalized. Forcing normalization.")
        faiss.normalize_L2(embeddings)
        
    index.add(embeddings)
    logging.info(f"Index built. Total vectors in index: {index.ntotal}")
    
    # Save index
    index_path = FAISS_INDEX_PATH.replace('.index', f'_{model_type}.index')
    metadata_out_path = METADATA_PATH.replace('.pkl', f'_{model_type}.pkl')

    faiss.write_index(index, index_path)
    logging.info(f"Saved FAISS index to {index_path}")
    
    # Copy metadata over strictly into the index/ folder
    with open(metadata_out_path, 'wb') as f:
        pickle.dump(metadata, f)
    logging.info(f"Saved metadata to {metadata_out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="insightface", choices=["insightface", "resnet50"])
    args = parser.parse_args()
    build_index(model_type=args.model)
