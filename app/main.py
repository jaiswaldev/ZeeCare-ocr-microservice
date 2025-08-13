from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path
from PIL import Image
import torch
import subprocess
import sys
import os
import io

try:
    import safetensors
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "safetensors"])

from safetensors.torch import load_file
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_DIR = "../TrOCR_Final_Model"  # Your fine-tuned model folder path
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory '{MODEL_DIR}' not found.")

# ===== Convert safetensors to bin if needed =====
safetensor_path = os.path.join(MODEL_DIR, "model.safetensors")
bin_path = os.path.join(MODEL_DIR, "pytorch_model.bin")

if not os.path.exists(bin_path) and os.path.exists(safetensor_path):
    print("Converting model.safetensors → pytorch_model.bin...")
    tensors = load_file(safetensor_path)
    torch.save(tensors, bin_path)

# ===== Load Model & Processor =====
try:
    processor = TrOCRProcessor.from_pretrained(MODEL_DIR, use_fast=True)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)
except Exception as e:
    raise RuntimeError(f"Failed to load model from {MODEL_DIR}: {e}")

print("Model loaded successfully!")

# Set model to eval mode
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ===== FastAPI App =====
app = FastAPI(title="TrOCR Handwriting OCR API")

# Allow CORS for frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "TrOCR OCR API is running."}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        # Read file bytes
        image_bytes = await file.read()

        # Convert bytes to PIL image
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Preprocess image
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

        # Generate prediction
        generated_ids = model.generate(pixel_values)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return JSONResponse({"predicted_text": generated_text})

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)