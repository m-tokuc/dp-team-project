from typing import Literal, Optional

from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    Pregnancies: int = Field(ge=0)
    Glucose: float = Field(ge=0)
    BloodPressure: float = Field(ge=0)
    SkinThickness: float = Field(ge=0)
    Insulin: float = Field(ge=0)
    BMI: float = Field(ge=0)
    DiabetesPedigreeFunction: float = Field(ge=0)
    Age: int = Field(ge=0)

    def to_list(self):
        return [self.Pregnancies, self.Glucose, self.BloodPressure, self.SkinThickness,
                self.Insulin, self.BMI, self.DiabetesPedigreeFunction, self.Age]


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
