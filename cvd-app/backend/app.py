from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

from model import ResNetViTCAF
from preprocess import clean_ecg

import os
from huggingface_hub import hf_hub_download
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "model" / "ecg_model.pt"

if not WEIGHTS.exists():
    WEIGHTS = Path(
        hf_hub_download(
            repo_id="anubhavdixit2004/cardioscan-model",
            filename="ecg_model.pt",
            token=os.getenv("HF_TOKEN")
        )
    )
CLASSES = ["Abnormal Heartbeat", "History of MI", "MI", "Normal Person"]  # training order

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = None
if WEIGHTS.exists():
    model = ResNetViTCAF("google/vit-base-patch16-224", num_labels=len(CLASSES))
    state = torch.load(WEIGHTS, map_location="cpu")
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in state:
                state = state[key]
    model.load_state_dict(state)  # strict: stops with an error if the weights do not match
    model.eval()
    print("Model loaded from", WEIGHTS)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)
@app.get("/health")
def health():
    return {"status": "running"}

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Model file model/ecg_model.pt is missing.")
    data = np.frombuffer(file.file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise HTTPException(400, "Could not read this image.")
    cleaned = clean_ecg(image)
    # Training images were saved to disk after cleaning, so repeat that save/load step
    ext = Path(file.filename or "").suffix.lower()
    ext = ext if ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff") else ".jpg"
    cleaned = cv2.imdecode(cv2.imencode(ext, cleaned)[1], cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        logits = model(pixel_values=transform(Image.fromarray(rgb)).unsqueeze(0)).logits
    probs = torch.softmax(logits, dim=1)[0].tolist()
    return {"probabilities": dict(zip(CLASSES, probs))}


if (ROOT / "frontend").exists():
    app.mount(
        "/",
        StaticFiles(
            directory=ROOT / "frontend",
            html=True
        )
    )
