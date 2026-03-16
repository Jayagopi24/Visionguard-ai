
import numpy as np
import time
from PIL import Image

GRADE_INFO = {
    0: {
        "label":       "No DR",
        "action":      "Routine check in 1 year",
        "urgency":     "Clear",
        "emoji":       "🟢",
        "color":       "green",
        "description": (
            "No signs of diabetic retinopathy detected. "
            "Optic disc and macula appear normal. "
            "No microaneurysms or hemorrhages visible."
        ),
    },
    1: {
        "label":       "Mild NPDR",
        "action":      "Annual monitoring recommended",
        "urgency":     "Low",
        "emoji":       "🔵",
        "color":       "blue",
        "description": (
            "Mild microaneurysms detected in peripheral retina. "
            "No significant hard exudates or neovascularization present. "
            "Regular annual monitoring required."
        ),
    },
    2: {
        "label":       "Moderate NPDR",
        "action":      "Follow-up in 3 months",
        "urgency":     "Medium",
        "emoji":       "🟡",
        "color":       "orange",
        "description": (
            "Multiple microaneurysms and hard exudates detected. "
            "Possible macula involvement. "
            "Specialist review needed within 3 months."
        ),
    },
    3: {
        "label":       "Severe NPDR",
        "action":      "Refer within 24 hours",
        "urgency":     "High",
        "emoji":       "🟠",
        "color":       "red",
        "description": (
            "Severe hemorrhages and venous beading detected. "
            "High-risk lesion zones identified near optic disc. "
            "Urgent specialist referral required within 24 hours."
        ),
    },
    4: {
        "label":       "Proliferative DR",
        "action":      "IMMEDIATE referral required",
        "urgency":     "Critical",
        "emoji":       "🔴",
        "color":       "red",
        "description": (
            "Neovascularization and proliferative lesions detected. "
            "Multiple high-intensity activation zones across retinal surface. "
            "Patient must be referred to ophthalmologist TODAY."
        ),
    },
}

def _mock_predict(pil_img: Image.Image) -> tuple[int, float]:
    """
    Realistic mock prediction for demo / hackathon presentation.
    Uses image brightness to generate deterministic, varied grades.
    Simulates ~2 second inference time.
    """
    time.sleep(0.3)  # Simulate inference time

    arr        = np.array(pil_img.convert("RGB"))
    brightness = arr.mean()
    variance   = arr.std()

    seed = int(brightness * 100 + variance * 10) % 100
    np.random.seed(seed)

    grade      = int(np.random.choice([0, 1, 2, 3, 4], p=[0.49, 0.07, 0.27, 0.05, 0.12]))
    confidence = round(float(np.random.uniform(72, 98)), 1)

    return grade, confidence

def predict(pil_img: Image.Image) -> dict:
    """
    Run DR classification on a PIL image.

    Returns a result dict with all info needed by the UI:
      grade, label, confidence, urgency, action, emoji,
      color, description
    """
    grade, confidence = _mock_predict(pil_img)

    info   = GRADE_INFO[grade]
    return {
        "grade":       grade,
        "confidence":  confidence,
        "label":       info["label"],
        "action":      info["action"],
        "urgency":     info["urgency"],
        "emoji":       info["emoji"],
        "color":       info["color"],
        "description": info["description"],
    }
