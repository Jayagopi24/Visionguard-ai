
import numpy as np
from PIL import Image

def generate_gradcam_demo(pil_img: Image.Image, grade: int) -> Image.Image:
    """
    Generate a realistic-looking Grad-CAM overlay using PIL + NumPy.
    Lesion hotspots scale with DR severity grade.

    Works entirely offline without a trained model.
    """
    img_rgb  = pil_img.convert("RGB").resize((320, 320))
    arr      = np.array(img_rgb, dtype=np.float32)
    h, w     = arr.shape[:2]
    cx, cy   = w // 2, h // 2
    Y, X     = np.ogrid[:h, :w]

    heat = np.zeros((h, w), dtype=np.float32)

    if grade > 0:
        np.random.seed(grade * 13 + 7)   # Deterministic per grade
        num_spots  = [0, 3, 6, 10, 15][grade]
        spot_sizes = [0, 18, 25, 32, 40][grade]

        for _ in range(num_spots):
            angle  = np.random.uniform(0, 2 * np.pi)
            dist   = np.random.uniform(35, (h // 2) - 30)
            lx     = int(cx + np.cos(angle) * dist)
            ly     = int(cy + np.sin(angle) * dist)
            radius = np.random.uniform(spot_sizes * 0.6, spot_sizes)
            spot   = np.exp(-((X - lx) ** 2 + (Y - ly) ** 2) / (2 * radius ** 2))
            heat  += spot * np.random.uniform(0.5, 1.0)

    heat = (heat / (heat.max() + 1e-8) * 255).astype(np.uint8)

    red   = heat
    green = (heat * 0.35).astype(np.uint8)
    blue  = np.clip(255 - heat * 1.5, 0, 255).astype(np.uint8)
    heatmap_rgb = np.stack([red, green, blue], axis=2)

    alpha   = 0.5 if grade > 0 else 0.0
    blended = (arr * (1 - alpha) + heatmap_rgb * alpha).clip(0, 255).astype(np.uint8)

    for dy in range(-12, 13):
        for dx in range(-12, 13):
            if dx * dx + dy * dy <= 144:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w:
                    blended[ny, nx] = [
                        min(blended[ny, nx, 0] + 40, 255),
                        min(blended[ny, nx, 1] + 30, 255),
                        int(blended[ny, nx, 2] * 0.5),
                    ]

    return Image.fromarray(blended)

def generate_gradcam(pil_img: Image.Image, grade: int) -> Image.Image:
    """Generate Grad-CAM heatmap. Uses demo mode by default."""
    return generate_gradcam_demo(pil_img, grade)
