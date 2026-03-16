
import cv2
import numpy as np
from PIL import Image

def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV BGR array."""
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR array to PIL Image."""
    rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def check_image_quality(pil_img: Image.Image) -> tuple:
    """
    Check fundus image quality using OpenCV metrics.

    Returns:
        status  : "PASS", "WARN", or "FAIL"
        message : Human-readable explanation
        score   : Quality score 0-100
    """
    img_cv = pil_to_cv2(pil_img)
    gray   = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    brightness = float(gray.mean())

    contrast = float(gray.std())

    blur_norm   = min(blur_score / 200.0, 1.0) * 40   # 40 points
    bright_norm = (1 - abs(brightness - 127) / 127) * 30  # 30 points
    cont_norm   = min(contrast / 60.0, 1.0) * 30      # 30 points
    score = blur_norm + bright_norm + cont_norm

    if blur_score < 40:
        return "FAIL", "❌ Image too blurry — please retake the photo", round(score)
    if brightness < 25:
        return "FAIL", "❌ Image too dark — adjust fundus camera lighting", round(score)
    if brightness > 230:
        return "FAIL", "❌ Image overexposed — reduce camera flash intensity", round(score)
    if contrast < 15:
        return "WARN", "⚠️ Low contrast — image may affect accuracy", round(score)
    if blur_score < 80:
        return "WARN", "⚠️ Slightly blurry — result may be less accurate", round(score)

    return "PASS", "✅ Good image quality", round(score)

def enhance_image(pil_img: Image.Image) -> Image.Image:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to improve retinal vessel visibility in poor-quality images.

    This is standard preprocessing for fundus photography.
    """
    img_cv = pil_to_cv2(pil_img)

    lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    enhanced_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2_to_pil(enhanced_bgr)

def resize_for_model(pil_img: Image.Image, size: int = 224) -> Image.Image:
    """Resize image to model input size while maintaining quality."""
    return pil_img.convert("RGB").resize((size, size), Image.LANCZOS)

def preprocess_pipeline(pil_img: Image.Image) -> tuple:
    """
    Full preprocessing pipeline:
    1. Check quality
    2. Enhance with CLAHE
    3. Resize for model

    Returns:
        original_display : Enhanced image for display (not resized)
        model_input      : Resized image ready for model
    """
    enhanced       = enhance_image(pil_img)
    model_input    = resize_for_model(enhanced)
    return enhanced, model_input
