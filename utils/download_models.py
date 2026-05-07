import os
import urllib.request
import zipfile
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def download_buffalo_l():
    home_dir = os.path.expanduser('~')
    models_dir = os.path.join(home_dir, '.insightface', 'models')
    buffalo_l_dir = os.path.join(models_dir, 'buffalo_l')
    
    # Check if a core file already exists to avoid redundant downloads
    if os.path.exists(os.path.join(buffalo_l_dir, 'det_10g.onnx')):
        logging.info(f"Models already exist in {buffalo_l_dir}")
        return

    os.makedirs(buffalo_l_dir, exist_ok=True)
    zip_path = os.path.join(models_dir, 'buffalo_l.zip')
    
    # Official deepinsight github release for v0.7 buffalo_l pack
    url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
    
    logging.info(f"Downloading buffalo_l weights (~325 MB) from {url}...")
    logging.info("Please wait, this might take a minute depending on your connection.")
    try:
        # Simplistic download
        urllib.request.urlretrieve(url, zip_path)
    except Exception as e:
        logging.error(f"Download failed: {e}")
        return
        
    logging.info(f"Download complete. Extracting to {buffalo_l_dir}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(buffalo_l_dir)
    except Exception as e:
        logging.error(f"Extraction failed: {e}")
        return
        
    logging.info("Cleaning up zip file...")
    os.remove(zip_path)
    logging.info("⭐ InsightFace 'buffalo_l' models downloaded successfully! You can now run the pipeline.")

if __name__ == "__main__":
    download_buffalo_l()
