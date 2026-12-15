"""Request/response schemas. Feature order and bounds follow data/model_schema.json (CDC BRFSS 2015)."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

# Exact model input order (must match data/model_schema.json -> feature_columns)
FEATURE_ORDER = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

Binary = Field(ge=0, le=1)


class PatientFeatures(BaseModel):
    HighBP: int = Binary
    HighChol: int = Binary
    CholCheck: int = Binary
    BMI: float = Field(ge=0, le=100)
    Smoker: int = Binary
    Stroke: int = Binary
    HeartDiseaseorAttack: int = Binary
    PhysActivity: int = Binary
    Fruits: int = Binary
    Veggies: int = Binary
    HvyAlcoholConsump: int = Binary
    AnyHealthcare: int = Binary
    NoDocbcCost: int = Binary
    GenHlth: int = Field(ge=1, le=5)
    MentHlth: int = Field(ge=0, le=30)
    PhysHlth: int = Field(ge=0, le=30)
    DiffWalk: int = Binary
    Sex: int = Binary
    Age: int = Field(ge=1, le=13)
    Education: int = Field(ge=1, le=6)
    Income: int = Field(ge=1, le=8)

    def to_list(self):
        return [getattr(self, name) for name in FEATURE_ORDER]


class PredictRequest(BaseModel):
    hospital_size: Literal["small", "medium", "large"]
    model_type: str
    response_mode: Literal["full_probability", "rounded_risk", "label_only"]
    features: PatientFeatures


class PredictResponse(BaseModel):
    hospital_size: str
    model_type: str
    response_mode: str
    prediction: int
    probability: Optional[float] = None
    risk_label: Optional[str] = None


class BatchPredictRequest(BaseModel):
    hospital_size: Literal["small", "medium", "large"]
    model_type: str
    response_mode: Literal["full_probability", "rounded_risk", "label_only"] = "full_probability"
    records: List[PatientFeatures]


class BatchPredictResponse(BaseModel):
    hospital_size: str
    model_type: str
    response_mode: str
    count: int
    predictions: List[int]
    probabilities: Optional[List[float]] = None
    risk_labels: Optional[List[str]] = None
