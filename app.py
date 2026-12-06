import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
CHECKPOINT = Path(__file__).with_name("checkpoint.json")


def load_base():
    source = os.environ.get("GPT2_PATH", BASE)
    kwargs = {"revision": REVISION} if source == BASE else {}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    model.requires_grad_(False).eval()
    return model, tokenizer


def prompt_ids(tokenizer, question):
    question_ids = tokenizer.encode(question.strip())[:384]
    return tokenizer.encode("Question: ") + question_ids + tokenizer.encode("\nAnswer:")


@lru_cache(maxsize=1)
def load_trained():
    model, tokenizer = load_base()
    saved = json.loads(CHECKPOINT.read_text())
    model.transformer.ln_f.load_state_dict({
        name: torch.tensor(value) for name, value in saved["qa_norm"].items()
    })
    return model, tokenizer, saved["bullet_bias"]


@torch.inference_mode()
def answer(question, length, bias):
    model, tokenizer, _ = load_trained()
    ids = torch.tensor([prompt_ids(tokenizer, question)])
    marker = tokenizer.encode(" •")[0]
    tokens = []
    cache = None
    has_words = False
    newline = tokenizer.encode("\n")[0]
    for step in range(length):
        output = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        scores = output.logits[0, -1].clone()
        if step == 0:
            scores[marker] += bias
        if not has_words:
            scores[newline] = scores[tokenizer.eos_token_id] = -torch.inf
        if len(tokens) >= 2:
            for j in range(len(tokens) - 2):
                if tokens[j:j+2] == tokens[-2:]:
                    scores[tokens[j+2]] = -torch.inf
        token = scores.argmax().item()
        if token == tokenizer.eos_token_id or (tokens and tokenizer.decode([token]) == "\n"):
            break
        tokens.append(token)
        has_words = has_words or any(c.isalnum() for c in tokenizer.decode([token]))
        ids = torch.tensor([[token]])
    return tokenizer.decode(tokens).strip()


class TextGenerationRequest(BaseModel):
    start_word: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    length: int = Field(default=40, ge=2, le=128)


@asynccontextmanager
async def lifespan(app):
    load_trained()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    return {"generated_text": answer(request.start_word, request.length, 0.0)}


@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest):
    _, _, bias = load_trained()
    return {"generated_text": answer(request.start_word, request.length, bias)}
