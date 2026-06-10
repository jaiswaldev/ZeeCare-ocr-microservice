from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from pathlib import Path
from PIL import Image
import torch
import subprocess
import sys
import os
import io


import cv2
import numpy as np

def preprocess_handwritten_image(img_path):
    # Read image
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Image not found or invalid path")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Noise removal (median filter preserves edges)
    denoised = cv2.medianBlur(gray, 3)

    # Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(denoised)

    # Adaptive thresholding (works best for handwriting)
    thresh = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # Morphological operations to clean text
    kernel = np.ones((2,2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Invert image (OCR models prefer black text on white bg)
    final = cv2.bitwise_not(cleaned)

    return final



try:
    import safetensors
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "safetensors"])

from safetensors.torch import load_file
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_DIR = "../TrOCR_Final_Model"
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory '{MODEL_DIR}' not found.")

safetensor_path = os.path.join(MODEL_DIR, "model.safetensors")
bin_path = os.path.join(MODEL_DIR, "pytorch_model.bin")

if not os.path.exists(bin_path) and os.path.exists(safetensor_path):
    print("Converting model.safetensors → pytorch_model.bin...")
    tensors = load_file(safetensor_path)
    torch.save(tensors, bin_path)

# Load fine-tuned and baseline models
processor = TrOCRProcessor.from_pretrained(MODEL_DIR)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR)

baseline_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
baseline_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device).eval()
baseline_model.to(device).eval()

print("Models loaded successfully!")

# FastAPI app setup
app = FastAPI(title="TrOCR Handwriting OCR API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "TrOCR OCR API is running."}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        return JSONResponse({"error": "Invalid file type. Please upload an image."}, status_code=400)

    try:
        image_bytes = await file.read()
        image = await run_in_threadpool(lambda: Image.open(io.BytesIO(image_bytes)).convert("RGB"))

        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            generated_ids = model.generate(pixel_values)

        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return JSONResponse({"predicted_text": generated_text})

    except Exception as e:
        import traceback
        return JSONResponse({"error": str(e), "trace": traceback.format_exc()}, status_code=500)

@app.post("/baseline_predict/")
async def baseline_predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        return JSONResponse({"error": "Invalid file type. Please upload an image."}, status_code=400)

    try:
        image_bytes = await file.read()
        image = await run_in_threadpool(lambda: Image.open(io.BytesIO(image_bytes)).convert("RGB"))

        pixel_values = baseline_processor(images=image, return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            generated_ids = baseline_model.generate(pixel_values)

        generated_text = baseline_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return JSONResponse({"predicted_text": generated_text})

    except Exception as e:
        import traceback
        return JSONResponse({"error": str(e), "trace": traceback.format_exc()}, status_code=500)
