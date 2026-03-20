# 👁 VisionGuard AI
### AI-Powered Diabetic Retinopathy Screening for Rural Eye Camps

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-green?style=flat-square)
![Offline](https://img.shields.io/badge/Works-100%25%20Offline-teal?style=flat-square)
![Accuracy](https://img.shields.io/badge/Accuracy-81.72%25-brightgreen?style=flat-square)

---

> **Screening every patient. Missing no one.**

Without VisionGuard AI — a doctor manually reviews 200 retinal images in 8 hours.
With VisionGuard AI — the doctor reviews only 20 critical cases in 30 minutes.
**That is a 10x improvement in efficiency.**

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Our Solution](#our-solution)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [How to Use](#how-to-use)
- [AI Model](#ai-model)
- [Project Structure](#project-structure)
- [Offline Operation](#offline-operation)
- [Future Roadmap](#future-roadmap)

---

## Problem Statement

Diabetic Retinopathy (DR) is the leading cause of preventable blindness worldwide.

| Fact | Number |
|------|--------|
| Diabetics worldwide | 422 million |
| Diabetics in India | 77 million |
| Blindness that is preventable | 80% |
| Ophthalmologist to patient ratio in rural India | 1 : 20,000 |
| Images a doctor reviews manually per day | 200 |
| Time taken for manual review | 6-8 hours |

At rural eye camps, doctors manually screen hundreds of retinal images one by one.
Critical patients get missed. People go blind not because treatment does not exist
but because screening is too slow.

---

## Our Solution

VisionGuard AI is an offline-first AI triage assistant that:

- Analyses retinal fundus images in under 2 seconds
- Grades DR severity from Grade 0 to Grade 4
- Auto-sorts patients into Urgent, Review, and Clear
- Works 100% offline with no internet needed at rural camps
- Speaks results in Tamil, Hindi, and English
- Costs absolutely Rs. 0 to deploy

---

## Features

| Feature | Description |
|---------|-------------|
| Batch Upload | Upload up to 20 fundus images at once |
| AI Grading (0-4) | EfficientNet-B4 classifies DR severity with confidence score |
| Image Quality Check | OpenCV detects blur and poor lighting before AI runs |
| CLAHE Enhancement | Auto-improves poor quality rural camera images |
| Grad-CAM Heatmaps | Shows exactly which retinal zones the AI focused on |
| Auto Triage | Sorts patients: Urgent, Review, Clear automatically |
| Doctor Verify | One-click confirm or override AI predictions |
| Voice Output | Speaks result in Tamil, Hindi, or English |
| PDF Referral Letter | Auto-generates referral for Grade 3+ patients |
| SQLite Database | Saves all patient data locally with no cloud needed |
| Training Data Export | Doctor corrections saved for model retraining |
| 100% Offline | Works at rural camps with zero internet |
| Mobile Friendly | Responsive design for phones and tablets |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11 | Main language |
| Streamlit | Web UI |
| EfficientNet-B4 (timm) | AI model architecture |
| ONNX Runtime | Fast offline inference |
| OpenCV | Image quality check + CLAHE |
| Albumentations | Training augmentation |
| SQLite | Local patient database |
| fpdf2 | PDF referral letter generation |
| gTTS | Tamil/Hindi/English voice output |
| APTOS 2019 | Training dataset (3,662 Indian retinal images) |
| Google Colab | Free GPU model training |

Total cost: Rs. 0 - everything free and open source

---

## Installation

### Requirements
- Python 3.11+
- VS Code (recommended)
- Internet (only for initial setup)

### Step 1 - Clone the repository
```bash
git clone https://github.com/YOURUSERNAME/visionguard-ai.git
cd visionguard-ai
```

### Step 2 - Create virtual environment
```bash
python -m venv venv
```

### Step 3 - Activate virtual environment

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### Step 4 - Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 - Generate audio files (run once, needs internet)
```bash
python generate_audio.py
```
This creates 15 MP3 files in the audio/ folder.
After this step, voice output works 100% offline.

### Step 6 - Run the app
```bash
streamlit run app.py
```

Browser opens automatically at http://localhost:8501

---

## How to Use

### For Doctors at Eye Camp:

1. Open terminal and run: streamlit run app.py
2. Click Launch VisionGuard AI on landing page
3. Click Browse files and select all patient fundus images at once
4. Click Analyse Patients - AI grades all images automatically
5. View Triage Dashboard - Urgent cases shown at top in red
6. Click View and Verify on any patient to see Grad-CAM heatmap
7. Click Confirm or Override to verify AI prediction
8. For Grade 3/4 patients click Download Referral PDF
9. Play voice output in Tamil/Hindi/English for field workers

### Accessing from other devices at camp:

Run with network access:
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Find your laptop IP:
```bash
ipconfig
```

Other devices open browser and go to:
```
http://YOUR_IP_ADDRESS:8501
```

---

## AI Model

### Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | EfficientNet-B4 with custom classifier head |
| Training Dataset | APTOS 2019 - 3,662 Indian retinal images |
| Train / Validation Split | 80% / 20% |
| Number of Classes | 5 (Grade 0 to Grade 4) |
| Best Validation Accuracy | 81.72% |
| Training Epochs | 25 |
| Optimizer | AdamW with differential learning rates |
| Export Format | ONNX (opset version 11) |
| Inference Speed | Under 2 seconds per image on CPU |

### DR Grading Scale

| Grade | Label | Urgency | Action |
|-------|-------|---------|--------|
| Grade 0 | No DR | Clear | Check in 1 year |
| Grade 1 | Mild NPDR | Low | Annual monitoring |
| Grade 2 | Moderate NPDR | Medium | Follow-up in 3 months |
| Grade 3 | Severe NPDR | High | Refer within 24 hours |
| Grade 4 | Proliferative DR | Critical | Immediate referral |

### Add Real AI Model

1. Train on Google Colab using train_on_colab.py (free T4 GPU)
2. Download model.onnx and model.onnx.data
3. Copy both files to project root folder
4. In utils/model.py change this line:
```python
grade, confidence = _real_predict(pil_img)
```

---

## Project Structure

```
visionguard-ai/
│
├── app.py                    - Main Streamlit application
├── requirements.txt          - Python dependencies
├── generate_audio.py         - Run once to create Tamil/Hindi/English MP3s
│
├── utils/
│   ├── model.py              - AI inference (ONNX Runtime)
│   ├── image_quality.py      - OpenCV quality check + CLAHE
│   ├── gradcam.py            - Grad-CAM heatmap generation
│   ├── database.py           - SQLite patient storage
│   ├── voice.py              - Tamil/Hindi/English voice output
│   └── pdf_report.py         - PDF referral letter generator
│
├── audio/                    - Pre-generated MP3 files (15 files)
│   ├── grade_0_ta.mp3        - Grade 0 in Tamil
│   ├── grade_0_hi.mp3        - Grade 0 in Hindi
│   ├── grade_0_en.mp3        - Grade 0 in English
│   └── ...
│
├── data/                     - Auto-created on first run
│   └── screening.db          - SQLite patient database
│
├── model.onnx                - Trained AI model (add after training)
└── model.onnx.data           - Model weights data file
```

---

## Offline Operation

VisionGuard AI works completely offline after setup:

| Component | How it works offline |
|-----------|---------------------|
| AI Model | ONNX Runtime runs model.onnx locally |
| Database | SQLite stores data in local file |
| Voice Output | Pre-generated MP3 files played locally |
| PDF Generation | fpdf2 generates PDFs on device |
| Image Processing | OpenCV runs entirely on device |
| UI | Streamlit runs local server at localhost:8501 |

Internet needed only once during initial setup at home.
At rural camp - zero internet required.

---

## What Makes Us Unique

| Feature | Other DR Tools | VisionGuard AI |
|---------|---------------|----------------|
| Internet requirement | Requires cloud | 100% offline |
| Language support | English only | Tamil + Hindi + English |
| Explainability | Black box AI | Grad-CAM heatmaps |
| Doctor feedback | One-way | Human-in-the-loop |
| Cost | Expensive | Rs. 0 completely free |
| Device requirement | High-end | Any basic laptop |

---

## Future Roadmap

### Short Term
- Real Grad-CAM using PyTorch gradients
- Patient progression tracking across camp visits
- Camp analytics dashboard with geographic maps
- WhatsApp integration for referral letters
- More languages: Kannada, Telugu, Malayalam

### Medium Term
- Mobile app for Android/iOS
- Multi-disease detection (glaucoma, cataracts)
- ABHA health ID system integration
- Telemedicine link for Grade 3/4 patients

### Long Term
- Government hospital API integration
- Insurance claim auto-submission
- Solar-powered portable deployment kit

---

## Environment Variables

VisionGuard AI requires NO environment variables or API keys.
Everything runs locally on the device.
No cloud services, no external APIs, no subscriptions required.

---

## Team

VisionGuard AI Team
Blueprints 2026 - Developer Student Community, SVCE

---

## Disclaimer

VisionGuard AI is a screening support tool and is NOT a clinical diagnostic device.
All AI predictions must be verified by a qualified ophthalmologist.
Not for standalone clinical use.

---

VisionGuard AI - Screening every patient. Missing no one.
