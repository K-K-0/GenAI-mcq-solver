import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForMultipleChoice

MODEL_PATH = "YOUR_USERNAME/mcq-solver"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForMultipleChoice.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

st.title("MCQ Solver")

question = st.text_area(
    "Enter your question:"
)

options = []

for i in range(5):
    option = st.text_input(f"Option {chr(65+i)}")
    options.append(option)

if st.button("Predict"):

    if not question.strip():
        st.error("Please enter a question.")
    elif any(not x.strip() for x in options):
        st.error("Please enter all 5 options.")
    else:

        encoding = tokenizer(
            [question] * 5,
            options,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        encoding = {
            k: v.unsqueeze(0)
            for k, v in encoding.items()
        }

        with torch.no_grad():
            outputs = model(**encoding)

        prediction = outputs.logits.argmax(-1).item()

        st.success(
            f"Predicted Answer: {chr(65 + prediction)}"
        )

        st.write(
            f"Answer text: {options[prediction]}"
        )