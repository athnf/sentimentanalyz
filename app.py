from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import csv
import os
from datetime import datetime

# MODIF: docs_url=None biar gak bentrok sama halaman buatan kita
app = FastAPI(title="Sentiment Analyzer", docs_url=None, redoc_url=None)

MODEL_PATH = "sentiment_model.pkl"
BASE_DATASET_PATH = "data/dataset.csv"
FEEDBACK_DATASET_PATH = "data/feedback.csv"

# Load model (Pastikan file .pkl ada di root folder)
try:
    model = joblib.load(MODEL_PATH)
except:
    print("⚠️ Model pkl tidak ditemukan! Pastikan sudah training model.")

# Ensure directories
os.makedirs("data", exist_ok=True)
if not os.path.exists("static"):
    os.makedirs("static", exist_ok=True)

# Ensure feedback csv exists
if not os.path.exists(FEEDBACK_DATASET_PATH):
    with open(FEEDBACK_DATASET_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label", "timestamp"])

# Templates & Static configuration
# Catatan: folder templates harus berisi index.html dan docs.html
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Helper for styling (optional, index.html sudah punya logika sendiri)
def label_style(label: str):
    label = label.lower()
    if label == "positive":
        return {"emoji": "✅", "color": "green"}
    if label == "negative":
        return {"emoji": "❌", "color": "red"}
    return {"emoji": "😐", "color": "gray"}

# --- ROUTES ---

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "result": None
    })

# MODIF: Route khusus untuk halaman dokumentasi buatan kita
@app.get("/docs", response_class=HTMLResponse)
async def get_documentation(request: Request):
    return templates.TemplateResponse("docs.html", {
        "request": request
    })

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, text: str = Form(...)):
    # Inference
    pred = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    confidence = float(probs.max())
    style = label_style(pred)

    return templates.TemplateResponse("index.html", {
        "request": request,
        "result": {
            "text": text,
            "prediction": pred,
            "confidence": round(confidence * 100, 2),
            "emoji": style["emoji"],
            "color": style["color"]
        }
    })

@app.post("/feedback")
async def feedback(text: str = Form(...), true_label: str = Form(...)):
    ts = datetime.now().isoformat(timespec="seconds")
    with open(FEEDBACK_DATASET_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([text, true_label, ts])
    
    # Setelah feedback, balik ke home
    return RedirectResponse(url="/", status_code=303)