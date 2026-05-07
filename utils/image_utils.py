import cv2
import numpy as np
from PIL import Image

def load_image_cv2(image_path: str) -> np.ndarray:
    """
    Loads an image using OpenCV and converts BGR to RGB.
    Returns: RGB numpy array.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def save_image_cv2(image: np.ndarray, save_path: str) -> bool:
    """
    Saves an RGB image using OpenCV.
    Converts RGB back to BGR for cv2.imwrite.
    """
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imwrite(save_path, img_bgr)

def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """
    Converts a PIL Image to an OpenCV RGB numpy array.
    """
    return np.array(pil_img.convert('RGB'))

def draw_bounding_box(image: np.ndarray, bbox: list, color=(0, 255, 0), thickness=2) -> np.ndarray:
    """
    Draws a bounding box on the image. BBox format: [x1, y1, x2, y2].
    Provides a copy of the image to ensure the original is untouched.
    """
    img_copy = image.copy()
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, thickness)
    return img_copy
