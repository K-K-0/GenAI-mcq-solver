from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForMultipleChoice
import torch
from pathlib import Path

app = FastAPI()

# Find the model folder relative to app.py
MODEL_PATH = "aadityyadav1/mcq_solver"


tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForMultipleChoice.from_pretrained(MODEL_PATH)
model.eval()



class MCQ(BaseModel):
    question: str
    options: list[str]


@app.post("/predict")
def predict(data: MCQ):

    question = data.question
    choices = data.options

    encoding = tokenizer(
        [question] * len(choices),
        choices,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    encoding = {k: v.unsqueeze(0) for k, v in encoding.items()}

    with torch.no_grad():
        logits = model(**encoding).logits

    pred = logits.argmax(-1).item()

    return {
        "predicted_index": pred,
        "predicted_answer": choices[pred]
    }