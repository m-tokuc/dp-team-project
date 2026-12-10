from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import database
from .model_loader import model_manager
from .schemas import PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    model_manager.load_all()
    yield


app = FastAPI(title="AGU Diabetes Risk API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "loaded_models_count": len(model_manager.models),
            "models": sorted(model_manager.models)}


@app.get("/models")
def models():
    return model_manager.list_models()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        pred, prob = model_manager.predict(req.hospital_size, req.model_type, req.features.to_list())
    except KeyError:
        raise HTTPException(404, f"Model not found: {req.hospital_size}_{req.model_type}")

    probability, label = None, None
    if req.response_mode == "full_probability":
        probability = round(prob, 4)
    elif req.response_mode == "rounded_risk":
        label = "Low Risk" if prob < 0.4 else ("Moderate Risk" if prob <= 0.7 else "High Risk")

    database.log_query(req.hospital_size, req.model_type, req.response_mode,
                       req.features.model_dump(), pred, probability, label)
    return PredictResponse(hospital_size=req.hospital_size, model_type=req.model_type,
                           response_mode=req.response_mode, prediction=pred,
                           probability=probability, risk_label=label)


@app.get("/logs")
def logs(limit: int = 50):
    return database.get_recent_logs(limit)
