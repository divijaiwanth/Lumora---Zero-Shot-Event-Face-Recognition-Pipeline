import os
import sys
import pickle
import faiss
import numpy as np
import logging
from typing import List, Dict, Any, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.retinaface import RetinaFaceDetector
from models.arcface import ArcFaceEmbedder
from utils.config import FAISS_INDEX_PATH, METADATA_PATH, FACE_SIZE, TOP_K_MATCHES
from utils.image_utils import load_image_cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class FaceSearchPipeline:
    """
    Search pipeline taking a query image, embedding it, and returning top FAISS matches.
    """
    def __init__(self, model_type: str = "insightface"):
        self.model_type = model_type
        self.detector = RetinaFaceDetector(use_gpu=True)
        self.embedder = ArcFaceEmbedder(use_gpu=True, model_type=model_type)
        
        # Determine paths dynamically
        self.index_path = FAISS_INDEX_PATH.replace('.index', f'_{model_type}.index')
        self.metadata_path = METADATA_PATH.replace('.pkl', f'_{model_type}.pkl')

        # Load index and metadata
        self.index = None
        self.metadata = []
        self._load_index()

    def _load_index(self):
        if not os.path.exists(self.index_path) or not os.path.exists(self.metadata_path):
            logging.error(f"FAISS index or metadata not found for model: {self.model_type}. Please build the index first.")
            return
            
        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
            
        # Optimization verify
        assert self.index.ntotal == len(self.metadata), "Index total vectors does not match metadata length!"
        logging.info(f"Search pipeline ready for model {self.model_type}.")

    def search_image(self, image_path: str, top_k: int = TOP_K_MATCHES, event_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Executes a search for a selfie.
        If event_id is supplied, post-filters results.
        """
        if self.index is None:
            return []
            
        try:
            img_rgb = load_image_cv2(image_path)
        except Exception as e:
            logging.error(f"Cannot load query image: {e}")
            return []
            
        faces = self.detector.detect_and_align(img_rgb, face_size=FACE_SIZE[0])
        
        if not faces:
            logging.warning("No face detected in query image.")
            return []
            
        # Take the largest face if multiple
        if len(faces) > 1:
            logging.info("Multiple faces detected in query image. Selecting the largest one.")
            faces = sorted(faces, key=lambda f: (f['bbox'][2]-f['bbox'][0])*(f['bbox'][3]-f['bbox'][1]), reverse=True)
            
        query_face = faces[0]
        query_emb = self.embedder.get_embedding(query_face['aligned_face_rgb'])
        
        if query_emb is None:
            return []
            
        # Prepare for FAISS search (needs batch dimension)
        query_emb = np.expand_dims(query_emb, axis=0)
        
        # If filtering, we fetch a large pool and filter down
        search_k = max(top_k * 10, min(self.index.ntotal, 500)) if event_id else top_k
        search_k = min(search_k, self.index.ntotal)
        
        scores, I = self.index.search(query_emb, search_k)
        
        results = []
        for score, idx in zip(scores[0], I[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
                
            meta = self.metadata[idx]
            
            # Bonus: Filter by event_id
            if event_id and meta.get('event_id') != event_id:
                continue
                
            # Copy meta strictly to avoid mutating state
            match_data = dict(meta)
            match_data['similarity_score'] = float(score)
            results.append(match_data)
            
            if len(results) >= top_k:
                break
                
        return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Search Face Index")
    parser.add_argument("--query", required=True, help="Path to selfie image")
    parser.add_argument("--event", help="Filter by event folder name")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--model", type=str, default="insightface", choices=["insightface", "resnet50"])
    args = parser.parse_args()
    
    pipeline = FaceSearchPipeline(model_type=args.model)
    results = pipeline.search_image(args.query, top_k=args.top_k, event_id=args.event)
    
    for r in results:
        print(f"Score: {r['similarity_score']:.4f} | Event: {r['event_id']} | File: {r['image_path']}")
