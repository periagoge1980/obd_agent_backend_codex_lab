from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict

app = FastAPI()

class AnalyzeRequest(BaseModel):
    codes: List[str] = []

@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> Dict:
    return {
        "severity": "Low" if not req.codes else "Medium",
        "codes": [{"code": c, "title": "Mock title"} for c in req.codes],
        "recommendations": [
            "This is mock data from a local backend.",
            "Replace with real OBD analysis logic later."
        ],
    }
