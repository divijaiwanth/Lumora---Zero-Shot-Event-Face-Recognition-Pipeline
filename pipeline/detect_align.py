import os
import sys
import glob
import json
import logging
from tqdm import tqdm

# Add root project dir to Python path to enable absolute imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.retinaface import RetinaFaceDetector
from utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, FACE_SIZE, DETECTION_THRESHOLD
from utils.image_utils import load_image_cv2, save_image_cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_dataset():
    """
    Scans data/raw/{event_id}/, detects faces, aligns them,
    and saves crops to data/processed/{event_id}/.
    Also creates a sidecar JSON with metadata (bbox, original image path).
    """
    detector = RetinaFaceDetector(use_gpu=True)
    
    event_folders = [f for f in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, f))]
    
    if not event_folders:
        logging.warning(f"No event folders found in {RAW_DATA_DIR}")
        return

    for event_id in event_folders:
        event_raw_path = os.path.join(RAW_DATA_DIR, event_id)
        event_proc_path = os.path.join(PROCESSED_DATA_DIR, event_id)
        os.makedirs(event_proc_path, exist_ok=True)
        
        # Get all images
        image_files = glob.glob(os.path.join(event_raw_path, "*.jpg")) + \
                      glob.glob(os.path.join(event_raw_path, "*.jpeg")) + \
                      glob.glob(os.path.join(event_raw_path, "*.png"))
                      
        logging.info(f"Processing event '{event_id}' with {len(image_files)} images.")
        
        for img_path in tqdm(image_files, desc=f"Detect & Align: {event_id}"):
            try:
                img_rgb = load_image_cv2(img_path)
            except Exception as e:
                logging.error(f"Error loading {img_path}: {e}")
                continue
                
            faces = detector.detect_and_align(img_rgb, face_size=FACE_SIZE[0])
            
            if not faces:
                # Handle edge case: No face detected
                logging.debug(f"No faces found in {img_path}")
                continue
                
            img_basename = os.path.splitext(os.path.basename(img_path))[0]
            
            for face_idx, face in enumerate(faces):
                if face['score'] < DETECTION_THRESHOLD:
                    continue
                    
                crop_name = f"{img_basename}_face{face_idx}.jpg"
                crop_path = os.path.join(event_proc_path, crop_name)
                
                # Save aligned face crop
                success = save_image_cv2(face['aligned_face_rgb'], crop_path)
                
                if success:
                    # Save metadata sidecar for the embedder
                    meta = {
                        "original_image_path": img_path,
                        "face_index": face_idx,
                        "event_id": event_id,
                        "bbox": face['bbox']
                    }
                    meta_path = os.path.join(event_proc_path, f"{img_basename}_face{face_idx}.json")
                    with open(meta_path, 'w') as f:
                        json.dump(meta, f)

if __name__ == "__main__":
    process_dataset()
    logging.info("Detection and Alignment pipeline complete.")
