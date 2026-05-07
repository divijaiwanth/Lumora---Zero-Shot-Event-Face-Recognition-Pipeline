import os

# Project root path resolution
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
EMBEDDINGS_DATA_DIR = os.path.join(DATA_DIR, "embeddings")

# Index paths
INDEX_DIR = os.path.join(BASE_DIR, "index")
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
METADATA_PATH = os.path.join(INDEX_DIR, "metadata.pkl")

# Face processing parameters
FACE_SIZE = (112, 112)
DETECTION_THRESHOLD = 0.5

# Search parameters
TOP_K_MATCHES = 5
SIMILARITY_THRESHOLD = 0.5  # Cosine similarity matching threshold

def ensure_directories():
    """Ensure that all required directories exist."""
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EMBEDDINGS_DATA_DIR,
        INDEX_DIR
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# Run directory checks on import
ensure_directories()
