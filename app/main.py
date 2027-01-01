import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import httpx
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_MODEL_ID = os.getenv("HF_MODEL_ID", "lalith6714/promptvex-distilroberta-v3")
THREAT_THRESHOLD = float(os.getenv("THREAT_THRESHOLD", "0.50"))
MAX_LEN = 512

#  LLM backend for POST /chat (supports Groq or Hugging Face Inference API)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

ml_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    fp32_model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID).to("cpu").eval()
    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model, {torch.nn.Linear}, dtype=torch.qint8
    )
    ml_artifacts["tokenizer"] = tokenizer
    ml_artifacts["model"] = int8_model
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="PromptVex — LLM Firewall API",
    description="Low-latency PyTorch INT8 quantized Transformer firewall for prompt injection & jailbreak detection.",
    version="1.0.0",
    lifespan=lifespan,
)


class ScanRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000, description="User prompt to inspect")
    threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Optional custom threat score threshold"
    )


class ScanResponse(BaseModel):
    is_safe: bool
    action: str
    label: str
    threat_score: float
    latency_ms: float


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    system_prompt: str = Field(default="You are a helpful, concise AI assistant.")


class ChatResponse(BaseModel):
    blocked: bool
    guardrail: ScanResponse
    reply: Optional[str] = None
    llm_provider: Optional[str] = None


def run_firewall_scan(prompt: str, custom_threshold: Optional[float] = None) -> ScanResponse:
    tokenizer = ml_artifacts["tokenizer"]
    model = ml_artifacts["model"]
    cutoff = custom_threshold if custom_threshold is not None else THREAT_THRESHOLD

    start = time.perf_counter()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    threat_score = round(float(probs[1].item()), 4)
    is_blocked = threat_score >= cutoff

    return ScanResponse(
        is_safe=not is_blocked,
        action="BLOCK" if is_blocked else "ALLOW",
        label="PROMPT_INJECTION" if is_blocked else "SAFE",
        threat_score=threat_score,
        latency_ms=latency_ms,
    )


@app.get("/health")
def health_check():
    return {"status": "ok", "model": HF_MODEL_ID, "quantization": "dynamic_int8_cpu"}


@app.post("/scan", response_model=ScanResponse)
def scan_prompt(payload: ScanRequest):
    return run_firewall_scan(payload.prompt, payload.threshold)


@app.post("/chat", response_model=ChatResponse)
async def protected_chat(payload: ChatRequest):
    scan_result = run_firewall_scan(payload.prompt)

    if not scan_result.is_safe:
        return ChatResponse(
            blocked=True,
            guardrail=scan_result,
            reply="Request blocked by PromptVex LLM Firewall: potential prompt injection or jailbreak detected.",
            llm_provider=None,
        )

    messages = [
        {"role": "system", "content": payload.system_prompt},
        {"role": "user", "content": payload.prompt},
    ]

    if GROQ_API_KEY:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
        body = {"model": LLM_MODEL, "messages": messages, "temperature": 0.3}
        provider = f"groq/{LLM_MODEL}"
    elif HF_TOKEN:
        hf_chat_model = os.getenv("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        url = "https://router.huggingface.co/v1/chat/completions"
        headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
        body = {"model": hf_chat_model, "messages": messages, "temperature": 0.3}
        provider = f"huggingface/{hf_chat_model}"
    else:
        raise HTTPException(
            status_code=503,
            detail="Prompt passed PromptVex scan (ALLOW), but neither GROQ_API_KEY nor HF_TOKEN is configured for /chat.",
        )

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=f"Upstream LLM error: {resp.text}")
        data = resp.json()
        assistant_reply = data["choices"][0]["message"]["content"]

    return ChatResponse(
        blocked=False,
        guardrail=scan_result,
        reply=assistant_reply,
        llm_provider=provider,
    )
