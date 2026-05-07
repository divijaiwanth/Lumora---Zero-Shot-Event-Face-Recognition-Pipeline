import os
import zipfile
import subprocess
import logging

# Add root project dir to Python path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.config import RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def download_dataset(dataset_name="cheungming/social-event-face-recognition"):
    """
    Downloads and extracts a Kaggle dataset directly to data/raw/
    Requires the kaggle CLI to be installed and authenticated via ~/.kaggle/kaggle.json
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    logging.info(f"Attempting to download dataset: {dataset_name}")
    logging.info("NOTE: This requires your Kaggle API key to be set up (~/.kaggle/kaggle.json).")
    
    try:
        # Run kaggle CLI command
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_name, "-p", RAW_DATA_DIR],
            check=True
        )
    except FileNotFoundError:
        logging.error("The 'kaggle' command was not found. Install it via 'pip install kaggle'")
        return
    except subprocess.CalledProcessError as e:
        logging.error(f"Download failed. Have you set up your Kaggle API token? Error: {e}")
        return

    # Extract the downloaded zip file
    zip_filename = dataset_name.split('/')[1] + ".zip"
    zip_path = os.path.join(RAW_DATA_DIR, zip_filename)
    
    if os.path.exists(zip_path):
        logging.info(f"Extracting dataset to {RAW_DATA_DIR}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(RAW_DATA_DIR)
            
        logging.info("Extraction complete. Deleting ZIP file to save space...")
        os.remove(zip_path)
        logging.info("Dataset is ready to be processed!")
    else:
        logging.error(f"Could not find the downloaded zip file at {zip_path}")

if __name__ == "__main__":
    download_dataset()
