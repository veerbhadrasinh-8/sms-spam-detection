"""Optional FastAPI inference endpoint."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predict import predict_message

app = FastAPI(title="SMS Spam Detection")


class SMSRequest(BaseModel):
    message: str


@app.post("/predict")
def predict(request: SMSRequest) -> dict:
    try:
        return predict_message(request.message)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
