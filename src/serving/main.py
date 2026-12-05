import time
import mlflow
from mlflow import MlflowClient
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_NAME = "fraud-model"
ALIAS = "champion"

model = None
model_version = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_version

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    client = MlflowClient()

    mv = client.get_model_version_by_alias(name=MODEL_NAME, alias=ALIAS)
    model_version = mv.version

    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{model_version}")
    model = model.get_raw_model()

    yield


app = FastAPI(
    title="Logistic Regression Model API",
    description="A simple API for serving logistic regression predictions.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    amount: float


class PredictionResponse(BaseModel):
    probability: list[float]
    inference_time: float


@app.get("/health")
def health_check():
    """Simple health check endpoint."""
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    """Accepts feature arrays, runs inference, and returns predicted class and probabilities."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    features = [[payload.amount]]

    start = time.perf_counter()
    probabilities = model.predict_proba(features)[0].tolist()
    inference_time = time.perf_counter() - start

    return PredictionResponse(
        probability=probabilities, inference_time=round(inference_time, 6)
    )