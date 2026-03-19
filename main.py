from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict
from ml_pipeline import career_model

app = FastAPI(title="Career Recommendation API")


class UserInput(BaseModel):
    features: Dict[str, int]


@app.get("/")
def home():
    return {"message": "Career Recommendation API Running 🚀"}


@app.post("/predict")
def predict(data: UserInput):
    result = career_model.predict(data.features)
    return {
        "status": "success",
        "data": result
    }
