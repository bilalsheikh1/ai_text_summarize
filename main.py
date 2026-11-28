import re
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from transformers import T5ForConditionalGeneration, T5Tokenizer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_summary_model"

# IMPORTANT: ye training wale preprocessing se match hona chahiye.
# Agar fine-tuning ke waqt input ke aage "summarize: " lagaya tha to yahan
# "summarize: " set karo, warna khali chhor do.
TASK_PREFIX = ""

MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 150
NUM_BEAMS = 4
MAX_INPUT_CHARS = 20_000

# ---------------------------------------------------------------------------
# App + model setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization using T5",
    version="1.0",
)

templates = Jinja2Templates(directory=str(BASE_DIR))

tokenizer = T5Tokenizer.from_pretrained(str(MODEL_DIR))
model = T5ForConditionalGeneration.from_pretrained(str(MODEL_DIR))

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()  # dropout off for inference

# Ek model instance pe parallel generate() calls safe nahi hoti,
# isliye requests ko serialize karte hain.
model_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class DialogueInput(BaseModel):
    dialogue: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS)


class SummaryOutput(BaseModel):
    summary: str
    truncated: bool  # True agar input 512 tokens se lamba tha aur kat gaya


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clean_data(text: str) -> str:
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)  # sirf asli html tags
    text = re.sub(r"\s+", " ", text)  # newlines + extra spaces
    return text.strip().lower()


def summarize_dialogue(dialogue: str) -> tuple[str, bool]:
    text = TASK_PREFIX + clean_data(dialogue)
    if not text.strip():
        raise ValueError("Dialogue is empty after cleaning.")

    # Truncation hui ya nahi, ye pehle check karte hain
    full_ids = tokenizer(text, truncation=False)["input_ids"]
    truncated = len(full_ids) > MAX_INPUT_TOKENS

    # padding nahi: single input ke liye 512 tak pad karna faltu compute hai
    inputs = tokenizer(
        text,
        max_length=MAX_INPUT_TOKENS,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with model_lock, torch.inference_mode():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            early_stopping=True,
        )

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary, truncated


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
# Plain `def` (async nahi): FastAPI isse threadpool mein chalata hai,
# to heavy inference event loop ko block nahi karti.
@app.post("/summarize", response_model=SummaryOutput)
@app.post("/summarize/", response_model=SummaryOutput, include_in_schema=False)
def summarize(dialogue_input: DialogueInput):
    try:
        summary, truncated = summarize_dialogue(dialogue_input.dialogue)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return SummaryOutput(summary=summary, truncated=truncated)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    # Naya Starlette signature: request pehla argument
    return templates.TemplateResponse(request, "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)