"""
Teralab Titanium 1.0 — Unified Universal Production Engine (Phones, Computers & Web Servers).
Derived from Google Gemma 4 (google/gemma-4-E4B-it) and enhanced by Teralab.
Supports both:
  1) backend="gguf": Portable llama.cpp / OpenAI-compatible inference (Mac/Windows/Linux/Android Termux, zero bitsandbytes)
  2) backend="transformers": 4-bit NF4 Double-Quant + QLoRA CUDA server inference (multimodal PyTorch)
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import time
import urllib.request
from typing import Any


MODEL_NAME = "Teralab Titanium 1.0"
BASE_MODEL_ID = "google/gemma-4-E4B-it"
DEFAULT_ADAPTER_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_gemma4_response(text: str) -> tuple[str, str]:
    """Split a Gemma 4 / Teralab Titanium 1.0 output into (thinking, answer)."""
    if "<|channel>thought" in text:
        if "<channel|>" in text:
            before, after = text.split("<channel|>", 1)
            thinking = before.split("<|channel>thought", 1)[-1].strip()
            answer = after
        else:
            thinking = text.split("<|channel>thought", 1)[-1].strip()
            answer = ""
    else:
        thinking = ""
        answer = text

    for tok in ("<turn|>", "<eos>", "<bos>", "<pad>", "<|channel>", "<channel|>"):
        answer = answer.replace(tok, "")
    return thinking.strip(), answer.strip()


def extract_python_block(text: str) -> str | None:
    """Extract the last Python fenced code block if present."""
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


class TeralabTitanium:
    """
    Universal inference wrapper for Teralab Titanium 1.0.
    - backend="gguf": runs portable Q4_K_M / Q8_0 GGUF via llama-server (works on any laptop/desktop/edge device).
    - backend="transformers": runs 4-bit NF4 + QLoRA adapter on CUDA GPU.
    - backend="auto": uses GGUF if `gguf_path` is provided or present locally without CUDA; else CUDA transformers.
    """

    def __init__(
        self,
        adapter_dir: str = DEFAULT_ADAPTER_DIR,
        base_model_id: str = BASE_MODEL_ID,
        backend: str = "auto",
        gguf_path: str | None = None,
        llama_server_bin: str = "llama-server",
        gguf_port: int = 18085,
        n_threads: int = 4,
        n_gpu_layers: int = -1,
        device_map: dict[str, int] | str | None = None,
    ) -> None:
        self.model_name = MODEL_NAME
        self.base_model_id = base_model_id
        self.adapter_dir = adapter_dir
        self._server_proc = None

        if backend == "auto":
            has_cuda = False
            try:
                import torch
                has_cuda = torch.cuda.is_available()
            except Exception:
                pass
            if gguf_path and os.path.exists(gguf_path):
                backend = "gguf"
            elif has_cuda and os.path.exists(os.path.join(adapter_dir, "adapter_model.safetensors")):
                backend = "transformers"
            else:
                backend = "gguf"

        self.backend = backend
        if self.backend == "gguf":
            if not gguf_path:
                for cand in (
                    os.path.join(adapter_dir, "teralab-titanium-1.0-Q4_K_M.gguf"),
                    "/content/teralab-titanium-1.0-universal/teralab-titanium-1.0-Q4_K_M.gguf",
                ):
                    if os.path.exists(cand):
                        gguf_path = cand
                        break
            assert gguf_path and os.path.exists(gguf_path), f"GGUF model file not found: {gguf_path}"
            self.gguf_path = gguf_path
            self.gguf_url = f"http://127.0.0.1:{gguf_port}/v1/chat/completions"
            cmd = [
                llama_server_bin,
                "-m", gguf_path,
                "--port", str(gguf_port),
                "--jinja",
                "-c", "4096",
                "-t", str(n_threads),
                "-ngl", str(n_gpu_layers),
            ]
            self._server_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{gguf_port}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.5)
        else:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["lm_head", "vision_tower", "audio_tower", "embed_vision", "embed_audio"],
            )
            self.processor = AutoProcessor.from_pretrained(adapter_dir)
            self.processor.tokenizer.padding_side = "left"
            base_model = AutoModelForMultimodalLM.from_pretrained(
                base_model_id,
                quantization_config=bnb_config,
                dtype=torch.bfloat16,
                device_map=device_map if device_map is not None else {"": 0},
            )
            self.model = PeftModel.from_pretrained(base_model, adapter_dir)
            self.model.eval()

    def close(self) -> None:
        if self._server_proc is not None:
            self._server_proc.terminate()
            try:
                self._server_proc.wait(timeout=5)
            except Exception:
                self._server_proc.kill()
            self._server_proc = None

    def chat(
        self,
        prompt_or_messages: str | list[dict[str, Any]],
        enable_thinking: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
        do_sample: bool = False,
        verify_code: bool = True,
    ) -> dict[str, Any]:
        messages = (
            [{"role": "user", "content": prompt_or_messages}]
            if isinstance(prompt_or_messages, str)
            else list(prompt_or_messages)
        )

        if self.backend == "gguf":
            payload = {
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": temperature if do_sample else 0.0,
                "top_p": top_p if do_sample else 1.0,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            req = urllib.request.Request(
                self.gguf_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode("utf-8"))
            msg = resp["choices"][0]["message"]
            thinking = (msg.get("reasoning_content") or "").strip()
            answer = (msg.get("content") or "").strip()
            if not thinking and "<|channel>thought" in answer:
                thinking, answer = parse_gemma4_response(answer)
            return {
                "model": self.model_name,
                "base_model": self.base_model_id,
                "backend": "gguf",
                "thinking": thinking,
                "answer": answer,
            }

        import torch
        with torch.inference_mode():
            tokenizer = self.processor.tokenizer
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
            enc = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            in_len = enc["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id or 0,
                "eos_token_id": [1, 106, 50],
                "repetition_penalty": 1.03,
            }
            if do_sample:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 40})
            else:
                gen_kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
            out_ids = self.model.generate(**enc, **gen_kwargs)
            raw_out = tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=False)

            if enable_thinking and "<|channel>thought" in raw_out and "<channel|>" not in raw_out:
                cont_prompt = rendered + raw_out + "\n<channel|>"
                cont_enc = tokenizer(cont_prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
                cont_ids = self.model.generate(
                    **cont_enc,
                    max_new_tokens=192,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id or 0,
                    eos_token_id=[1, 106, 50],
                )
                raw_out = raw_out + "\n<channel|>" + tokenizer.decode(
                    cont_ids[0, cont_enc["input_ids"].shape[1] :], skip_special_tokens=False
                )

            thinking, answer = parse_gemma4_response(raw_out)

            if verify_code:
                for _ in range(2):
                    py_code = extract_python_block(answer)
                    if not py_code:
                        break
                    try:
                        ast.parse(py_code)
                        break
                    except SyntaxError as err:
                        repair_messages = messages + [
                            {"role": "assistant", "content": answer},
                            {"role": "user", "content": f"Il codice Python ha un errore di sintassi ({err}). Correggilo e restituisci solo ```python ... ```."},
                        ]
                        rep_rendered = self.processor.apply_chat_template(
                            repair_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                        )
                        rep_enc = tokenizer(rep_rendered, return_tensors="pt", add_special_tokens=False).to(self.model.device)
                        rep_ids = self.model.generate(
                            **rep_enc, max_new_tokens=320, do_sample=False, temperature=None, top_p=None, top_k=None,
                            pad_token_id=tokenizer.pad_token_id or 0, eos_token_id=[1, 106, 50],
                        )
                        _, repaired_ans = parse_gemma4_response(
                            tokenizer.decode(rep_ids[0, rep_enc["input_ids"].shape[1] :], skip_special_tokens=False)
                        )
                        if repaired_ans:
                            answer = repaired_ans

        return {
            "model": self.model_name,
            "base_model": self.base_model_id,
            "backend": "transformers",
            "thinking": thinking,
            "answer": answer,
        }


def create_fastapi_app():
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Teralab Titanium 1.0 API", version="1.0.0")
    engine = TeralabTitanium()

    class ChatRequest(BaseModel):
        messages: list[dict[str, Any]]
        enable_thinking: bool = True
        max_new_tokens: int = 512

    @app.get("/health")
    def health():
        return {"status": "ok", "model": MODEL_NAME, "derived_from": BASE_MODEL_ID, "backend": engine.backend}

    @app.post("/v1/chat")
    def chat_endpoint(req: ChatRequest):
        return engine.chat(req.messages, enable_thinking=req.enable_thinking, max_new_tokens=req.max_new_tokens)

    return app


if __name__ == "__main__":
    engine = TeralabTitanium()
    try:
        res = engine.chat("Ciao! Chi sei e da quale modello derivi?")
        print(f"[{res['model']}] backend={res['backend']}")
        print("Pensiero:", res["thinking"])
        print("Risposta:", res["answer"])
    finally:
        engine.close()
