🛡️ PromptVex — Low-Latency PyTorch & FastAPI LLM Firewall

PromptVex is a real-time security middleware designed to sit in front of Large Language Models (LLMs), inspecting incoming user prompts on CPU in milliseconds to detect and block prompt injections and jailbreak attempts before any LLM tokens are spent.

🏗️ Architecture Overview

Show Code
Download diagram SVG

Core Engineering Highlights

• Native PyTorch Fine-Tuning: Fine-tuned distilroberta-base on deepset/prompt-injections using a custom PyTorch training loop (AdamW, linear warmup scheduler, gradient clipping, and Precision/Recall/F1 evaluation).
• CPU Latency Optimization: Applied PyTorch Dynamic INT8 Quantization (torch.ao.quantization.quantize_dynamic) to shrink linear layers and accelerate local CPU inference.
• Dual-Mode FastAPI Microservice:
	• POST /scan — Zero-API-key standalone firewall check returning is_safe, action (ALLOW / BLOCK), threat_score, and latency_ms.
	• POST /chat — End-to-end protected LLM gateway that blocks malicious prompts immediately and forwards safe prompts to an open-weight LLM (Qwen-2.5 / Llama-3.2).

📊 CPU Inference Benchmark (FP32 vs. Dynamic INT8)

(Metrics below will be updated after tomorrow's Colab T4 training & CPU benchmark run)

Precision	Avg CPU Latency (ms)	Speedup	Validation F1	Recall (Injection)
FP32 Baseline
	TBD ms	1.00x	TBD	TBD
Dynamic INT8
	TBD ms	TBD x	TBD	TBD

📊 CPU Inference Benchmark (FP32 vs. Dynamic INT8)Export to Sheets
