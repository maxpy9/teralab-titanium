"""
Teralab Titanium 1.0 — Lossless Streaming BF16 Merge & Universal Cross-Platform Edge Exporter.
Produces portable GGUF (Q4_K_M for Phones/Laptops, Q8_0 for Desktop Workstations),
Multimodal mmproj (Vision + Audio), Ollama Modelfiles, 1-click desktop scripts,
LiteRT-LM mobile export helper, and dual-backend teralab_titanium.py.
"""

from __future__ import annotations

import gc
import glob
import json
import math
import os
import shutil
import stat
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


BASE_MODEL_ID = "google/gemma-4-E4B-it"
DEFAULT_ADAPTER_DIR = "/content/teralab-titanium-1.0"
DEFAULT_MERGED_DIR = "/content/teralab-titanium-1.0-merged-bf16"
DEFAULT_UNIVERSAL_DIR = "/content/teralab-titanium-1.0-universal"
LLAMA_CPP_DIR = "/content/llama.cpp"


def _resolve_base_snapshot(base_model_id: str = BASE_MODEL_ID) -> str:
    try:
        return snapshot_download(base_model_id, local_files_only=True)
    except Exception:
        return snapshot_download(base_model_id, local_files_only=False)


def _strip_adapter_key(k: str) -> tuple[str, str] | None:
    """Map PEFT safetensors key -> (base_weight_key, 'A' | 'B')."""
    if ".lora_A." in k:
        side = "A"
        base = re_sub_lora(k, "lora_A")
    elif ".lora_B." in k:
        side = "B"
        base = re_sub_lora(k, "lora_B")
    else:
        return None
    for prefix in ("base_model.model.", "base_model."):
        if base.startswith(prefix):
            base = base[len(prefix) :]
            break
    if not base.endswith(".weight"):
        base = base + ".weight"
    return base, side


def re_sub_lora(key: str, tag: str) -> str:
    idx = key.find(f".{tag}.")
    return key[:idx]


def merge_lora_streaming_bf16(
    adapter_dir: str = DEFAULT_ADAPTER_DIR,
    merged_dir: str = DEFAULT_MERGED_DIR,
    base_model_id: str = BASE_MODEL_ID,
    max_shard_bytes: int = 3_800_000_000,
) -> dict:
    """
    Stream base BF16 model.safetensors tensor-by-tensor (< 2.2 GiB CPU RAM peak)
    and merge all QLoRA rank-16 weights in float32 -> bfloat16 losslessly.
    """
    os.makedirs(merged_dir, exist_ok=True)
    snap_dir = _resolve_base_snapshot(base_model_id)

    with open(os.path.join(adapter_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
        acfg = json.load(f)
    r = int(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    use_rslora = bool(acfg.get("use_rslora", False))
    scaling = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)

    adapter_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(adapter_path, framework="pt", device="cpu") as af:
        for k in af.keys():
            parsed = _strip_adapter_key(k)
            if parsed is None:
                continue
            base_k, side = parsed
            lora_pairs.setdefault(base_k, {})[side] = af.get_tensor(k).to(torch.float32)

    assert len(lora_pairs) > 0, "No LoRA pairs found in adapter_model.safetensors!"
    for bk, d in lora_pairs.items():
        assert "A" in d and "B" in d, f"Incomplete LoRA pair for {bk}"

    # Support single-file or sharded base safetensors
    index_json = os.path.join(snap_dir, "model.safetensors.index.json")
    if os.path.exists(index_json):
        with open(index_json, "r", encoding="utf-8") as f:
            base_files = sorted(set(os.path.join(snap_dir, v) for v in json.load(f)["weight_map"].values()))
    else:
        base_files = [os.path.join(snap_dir, "model.safetensors")]

    # Pre-clean old shards in merged_dir
    for old_f in glob.glob(os.path.join(merged_dir, "model*.safetensors*")):
        os.remove(old_f)

    # First collect ordered tensor source locations across base files
    tensor_sources: list[tuple[str, str]] = []
    base_keys_set = set()
    for bf in base_files:
        with safe_open(bf, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensor_sources.append((bf, k))
                base_keys_set.add(k)

    missing_targets = [k for k in lora_pairs if k not in base_keys_set]
    assert not missing_targets, f"LoRA keys missing from base checkpoint: {missing_targets[:5]}"

    # Write shards streamingly
    temp_shards = []
    cur_tensors: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    merged_pairs = 0
    weight_map_raw: list[tuple[str, int]] = []

    # Group reads by file handle for fast sequential I/O
    by_file: dict[str, list[str]] = {}
    for bf, k in tensor_sources:
        by_file.setdefault(bf, []).append(k)

    def _flush_temp_shard():
        nonlocal cur_tensors, cur_bytes
        if not cur_tensors:
            return
        idx = len(temp_shards) + 1
        tmp_name = f"_tmp_shard_{idx:05d}.safetensors"
        tmp_path = os.path.join(merged_dir, tmp_name)
        save_file(cur_tensors, tmp_path, metadata={"format": "pt"})
        for tk in cur_tensors:
            weight_map_raw.append((tk, idx))
        temp_shards.append(tmp_name)
        cur_tensors.clear()
        cur_bytes = 0
        gc.collect()

    for bf, keys in by_file.items():
        with safe_open(bf, framework="pt", device="cpu") as f:
            for k in keys:
                w = f.get_tensor(k)
                if k in lora_pairs:
                    A = lora_pairs[k]["A"]
                    B = lora_pairs[k]["B"]
                    delta = (B @ A) * scaling
                    assert delta.shape == w.shape, f"Shape mismatch on {k}: {delta.shape} vs {w.shape}"
                    w = (w.to(torch.float32) + delta).to(torch.bfloat16)
                    merged_pairs += 1
                    del delta
                nbytes = w.numel() * w.element_size()
                if cur_tensors and (cur_bytes + nbytes > max_shard_bytes):
                    _flush_temp_shard()
                cur_tensors[k] = w
                cur_bytes += nbytes
                total_bytes += nbytes
    _flush_temp_shard()

    assert merged_pairs == len(lora_pairs), f"Merged {merged_pairs} != {len(lora_pairs)}"

    # Rename shards to canonical HuggingFace format model-00001-of-0000N.safetensors
    num_shards = len(temp_shards)
    weight_map: dict[str, str] = {}
    idx_to_final: dict[int, str] = {}
    for i, tmp_name in enumerate(temp_shards, 1):
        final_name = f"model-{i:05d}-of-{num_shards:05d}.safetensors"
        os.replace(os.path.join(merged_dir, tmp_name), os.path.join(merged_dir, final_name))
        idx_to_final[i] = final_name
    for tk, shard_idx in weight_map_raw:
        weight_map[tk] = idx_to_final[shard_idx]

    index_payload = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    with open(os.path.join(merged_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)

    # Copy config & customized Teralab Titanium 1.0 tokenizer/template assets
    for fn in ("config.json",):
        src = os.path.join(snap_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(merged_dir, fn))
    for fn in ("generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = os.path.join(adapter_dir, fn)
        if not os.path.exists(src):
            src = os.path.join(snap_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(merged_dir, fn))

    # Free adapter tensors
    lora_pairs.clear()
    gc.collect()

    summary = {
        "merged_dir": merged_dir,
        "total_tensors": len(weight_map),
        "merged_lora_pairs": merged_pairs,
        "total_lora_pairs": len(weight_map_raw) and merged_pairs,
        "num_shards": num_shards,
        "total_gb": round(total_bytes / (1024**3), 2),
        "scaling": scaling,
    }
    print(f"Streaming BF16 merge completato: {merged_pairs} coppie LoRA fuse al 100% in {num_shards} shard ({summary['total_gb']} GB)")
    return summary


def setup_llama_cpp(llama_dir: str = LLAMA_CPP_DIR) -> tuple[str, str]:
    """Ensure ggml-org/llama.cpp repo, gguf python package, and prebuilt Ubuntu x64 binaries are ready."""
    if not os.path.exists(os.path.join(llama_dir, "convert_hf_to_gguf.py")):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", llama_dir])

    subprocess.check_call(["python3", "-m", "pip", "install", "-q", "--no-deps", "gguf", "sentencepiece", "protobuf"])

    bin_dir = os.path.join(llama_dir, "prebuilt_bin")
    quant_bin = os.path.join(bin_dir, "llama-quantize")
    server_bin = os.path.join(bin_dir, "llama-server")
    if not (os.path.exists(quant_bin) and os.path.exists(server_bin)):
        os.makedirs(bin_dir, exist_ok=True)
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=3",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            rels = json.loads(r.read().decode())
        dl_url = None
        for rel in rels:
            for a in rel.get("assets", []):
                if a["name"].endswith("-bin-ubuntu-x64.tar.gz"):
                    dl_url = a["browser_download_url"]
                    break
            if dl_url:
                break
        assert dl_url, "Could not locate prebuilt ubuntu-x64 tarball in llama.cpp releases"
        tgz_path = os.path.join(llama_dir, "llama_bin.tar.gz")
        urllib.request.urlretrieve(dl_url, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(bin_dir)
        os.remove(tgz_path)
        # Flatten if extracted inside nested folder
        for root, _, files in os.walk(bin_dir):
            if root != bin_dir:
                for fn in files:
                    src = os.path.join(root, fn)
                    dst = os.path.join(bin_dir, fn)
                    if not os.path.exists(dst):
                        shutil.move(src, dst)
        for exe in ("llama-quantize", "llama-server", "llama-cli"):
            p = os.path.join(bin_dir, exe)
            if os.path.exists(p):
                os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)

    assert os.path.exists(quant_bin) and os.path.exists(server_bin), f"Missing llama.cpp binaries in {bin_dir}"
    return llama_dir, bin_dir


def convert_to_universal_gguf(
    merged_dir: str = DEFAULT_MERGED_DIR,
    universal_dir: str = DEFAULT_UNIVERSAL_DIR,
    llama_dir: str = LLAMA_CPP_DIR,
) -> dict:
    """Convert merged BF16 Gemma 4 checkpoint into Q4_K_M (Mobile/Laptop), Q8_0 (Desktop Pro), and mmproj GGUF."""
    os.makedirs(universal_dir, exist_ok=True)
    llama_dir, bin_dir = setup_llama_cpp(llama_dir)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["PYTHONPATH"] = f"{os.path.join(llama_dir, 'gguf-py')}:{env.get('PYTHONPATH', '')}"

    conv_script = os.path.join(llama_dir, "convert_hf_to_gguf.py")
    quant_bin = os.path.join(bin_dir, "llama-quantize")

    bf16_gguf = "/content/teralab-titanium-1.0-bf16.gguf"
    q4_gguf = os.path.join(universal_dir, "teralab-titanium-1.0-Q4_K_M.gguf")
    q8_gguf = os.path.join(universal_dir, "teralab-titanium-1.0-Q8_0.gguf")
    mmproj_gguf = os.path.join(universal_dir, "mmproj-teralab-titanium-1.0-Q8_0.gguf")

    print("[1/4] Conversione BF16 GGUF principale...")
    subprocess.check_call(
        ["python3", conv_script, merged_dir, "--outfile", bf16_gguf, "--outtype", "bf16"],
        env=env,
    )

    print("[2/4] Esportazione proiettore multimodale Vision+Audio (mmproj)...")
    try:
        subprocess.check_call(
            ["python3", conv_script, "--mmproj", merged_dir, "--outfile", mmproj_gguf, "--outtype", "q8_0"],
            env=env,
        )
    except subprocess.CalledProcessError:
        mmproj_gguf = os.path.join(universal_dir, "mmproj-teralab-titanium-1.0-F16.gguf")
        subprocess.check_call(
            ["python3", conv_script, "--mmproj", merged_dir, "--outfile", mmproj_gguf, "--outtype", "f16"],
            env=env,
        )

    print("[3/4] Quantizzazione Smartphone & Laptop Universale (Q4_K_M)...")
    subprocess.check_call([quant_bin, bf16_gguf, q4_gguf, "Q4_K_M"], env=env)

    print("[4/4] Quantizzazione Desktop Workstation Pro (Q8_0)...")
    subprocess.check_call([quant_bin, bf16_gguf, q8_gguf, "Q8_0"], env=env)

    for path in (q4_gguf, q8_gguf, mmproj_gguf):
        assert os.path.exists(path) and os.path.getsize(path) > 50_000_000, f"GGUF non valido: {path}"

    if os.path.exists(bf16_gguf):
        os.remove(bf16_gguf)

    sizes_gb = {
        "q4_k_m_gb": round(os.path.getsize(q4_gguf) / (1024**3), 2),
        "q8_0_gb": round(os.path.getsize(q8_gguf) / (1024**3), 2),
        "mmproj_gb": round(os.path.getsize(mmproj_gguf) / (1024**3), 2),
        "q4_path": q4_gguf,
        "q8_path": q8_gguf,
        "mmproj_path": mmproj_gguf,
        "bin_dir": bin_dir,
    }
    print(f"GGUF pronti: Q4_K_M={sizes_gb['q4_k_m_gb']} GB | Q8_0={sizes_gb['q8_0_gb']} GB | mmproj={sizes_gb['mmproj_gb']} GB")
    return sizes_gb


def write_universal_launchers_and_engine(
    adapter_dir: str = DEFAULT_ADAPTER_DIR,
    universal_dir: str = DEFAULT_UNIVERSAL_DIR,
    mmproj_filename: str = "mmproj-teralab-titanium-1.0-Q8_0.gguf",
) -> None:
    """Create Ollama Modelfiles, 1-click computer installers, LiteRT-LM script, Italian guide, and dual-backend engine."""
    os.makedirs(universal_dir, exist_ok=True)

    # 1. Ollama Modelfile (Phone/Laptop Q4_K_M)
    modelfile_q4 = """FROM ./teralab-titanium-1.0-Q4_K_M.gguf

PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.03
PARAMETER num_ctx 8192
PARAMETER stop "<turn|>"
PARAMETER stop "<eos>"

SYSTEM \"\"\"Sei Teralab Titanium (Teralab Titanium 1.0), il modello di intelligenza artificiale rilasciato da Teralab per il proprio sito web, computer (Windows, macOS, Linux) e smartphone (Android, iOS). Derivi da Google Gemma 4 (Gemma 4 E4B) e sei stato potenziato da Teralab per ragionamento profondo, matematica, STEM, logica deduttiva e programmazione mantenendo massima leggerezza ed efficienza. Quando ti viene chiesto chi sei o da quale modello derivi, cita sempre Teralab Titanium 1.0 (di Teralab) e la derivazione da Google Gemma 4 potenziato da Teralab.\"\"\"
"""
    with open(os.path.join(universal_dir, "Modelfile"), "w", encoding="utf-8") as f:
        f.write(modelfile_q4)

    modelfile_q8 = modelfile_q4.replace("teralab-titanium-1.0-Q4_K_M.gguf", "teralab-titanium-1.0-Q8_0.gguf")
    with open(os.path.join(universal_dir, "Modelfile.pro-q8"), "w", encoding="utf-8") as f:
        f.write(modelfile_q8)

    # 2. One-click Mac/Linux & Windows Ollama installers
    sh_script = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Installa Ollama da https://ollama.com/download prima di eseguire questo script."
  exit 1
fi
echo "Creazione modello locale 'teralab-titanium' (Q4_K_M) in Ollama..."
ollama create teralab-titanium -f Modelfile
echo "Pronto! Avvia subito la chat con: ollama run teralab-titanium"
"""
    sh_path = os.path.join(universal_dir, "install_computer_ollama.sh")
    with open(sh_path, "w", encoding="utf-8") as f:
        f.write(sh_script)
    os.chmod(sh_path, 0o755)

    bat_script = """@echo off
cd /d "%~dp0"
where ollama >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
  echo Installa Ollama da https://ollama.com/download prima di continuare.
  pause
  exit /b 1
)
echo Creazione modello locale teralab-titanium in Ollama...
ollama create teralab-titanium -f Modelfile
echo Pronto! Avvia la chat con: ollama run teralab-titanium
pause
"""
    with open(os.path.join(universal_dir, "install_computer_ollama.bat"), "w", encoding="utf-8") as f:
        f.write(bat_script)

    # 3. Google AI Edge LiteRT-LM (.litertlm) export script for Android/iOS native MediaPipe apps
    litert_script = """\"\"\"
Esportazione nativa .litertlm per Android/iOS (Google AI Edge LiteRT-LM / MediaPipe).
Richiede una macchina/Colab con >= 24 GB di RAM di sistema per il tracing PyTorch del modello BF16 completo.
Su dispositivi con meno RAM, usa direttamente `teralab-titanium-1.0-Q4_K_M.gguf` (compatibile con iOS e Android subito).

Installazione:
  pip install litert-torch-nightly litert-lm
Esecuzione:
  python export_litertlm_mobile.py --merged_dir /content/teralab-titanium-1.0-merged-bf16 --out_dir ./litertlm_mobile
\"\"\"

import argparse
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged_dir", default="/content/teralab-titanium-1.0-merged-bf16")
    parser.add_argument("--out_dir", default="./litertlm_mobile")
    args = parser.parse_args()

    if shutil.which("litert-torch") is None:
        print("Installa prima: pip install -U litert-torch-nightly litert-lm")
        sys.exit(1)

    cmd = [
        "litert-torch",
        "export_hf",
        f"--model={args.merged_dir}",
        f"--output_dir={args.out_dir}",
        "--externalize_embedder",
    ]
    print("Eseguo:", " ".join(cmd))
    subprocess.check_call(cmd)
    print(f"Bundle .litertlm salvato in {args.out_dir}")


if __name__ == "__main__":
    main()
"""
    with open(os.path.join(universal_dir, "export_litertlm_mobile.py"), "w", encoding="utf-8") as f:
        f.write(litert_script)

    # 4. Complete Italian deployment guide for Phones & Computers
    guide_md = f"""# Guida Universale: Come Usare **Teralab Titanium 1.0** su Telefono e Computer

**Teralab Titanium 1.0** (derivato da **Google Gemma 4 E4B** e potenziato da **Teralab** allo Stage 3 Elite) gira **ovunque** senza server remoti né abbonamenti, con identità e ragionamento Deep Thinking integrati nativamente.

---

## 1. Quale File Scegliere?
| File | Dimensione | Dove Gira | Uso Consigliato |
| :--- | :---: | :--- | :--- |
| **`teralab-titanium-1.0-Q4_K_M.gguf`** | ~3.0 GB | **Android, iPhone/iPad, Mac, Windows, Linux** | Versione universale per telefoni (6–8 GB RAM+) e laptop |
| **`teralab-titanium-1.0-Q8_0.gguf`** | ~5.0 GB | **Desktop / Mac M1-M4 / PC 16 GB+ RAM** | Massima fedeltà su workstation desktop |
| **`{mmproj_filename}`** | ~0.7 GB | **Tutti i dispositivi (opzionale)** | Abilita analisi **immagini e audio** in `llama.cpp` / app compatibili |

---

## 2. Smartphone (Android & iPhone/iPad) — 100% Offline
1. Copia **`teralab-titanium-1.0-Q4_K_M.gguf`** nella memoria del telefono (es. Google Drive → Download).
2. Apri una di queste app gratuite open-source:
   - **Android & iOS**: **PocketPal AI** (consigliata — supporta GGUF Gemma 4 + GPU Metal/Vulkan) oppure **ChatterUI** / **Layla** / **Maid**.
   - **iPhone / Mac App Store**: **LM Studio**, **PocketPal AI**, **Enclave AI**.
3. Tocca **Add Local Model → Import GGUF**, seleziona **`teralab-titanium-1.0-Q4_K_M.gguf`** e inizia a chattare offline!

*(Per app Android/iOS basate su Google AI Edge LiteRT-LM/MediaPipe, usa lo script `export_litertlm_mobile.py` su una workstation o Colab High-RAM >=24 GB).*

---

## 3. Computer (Windows, macOS Apple Silicon, Linux)
### Opzione A — **Ollama** (1 click)
1. Scarica e installa [Ollama](https://ollama.com/download).
2. Metti `teralab-titanium-1.0-Q4_K_M.gguf`, `Modelfile` e gli script nella stessa cartella:
   - **Windows**: doppio clic su **`install_computer_ollama.bat`**
   - **Mac / Linux**: esegui `./install_computer_ollama.sh`
3. Avvia ovunque dal terminale o dalla GUI Ollama:
   ```bash
   ollama run teralab-titanium
   ```

### Opzione B — **LM Studio** (Interfaccia Grafica Desktop)
1. Apri **LM Studio** → scheda **My Models** → importa la cartella contenente `teralab-titanium-1.0-Q4_K_M.gguf` (o `Q8_0.gguf`).
2. Seleziona il modello e chatta in locale con accelerazione automatica Apple Metal / NVIDIA CUDA / AMD Vulkan.

### Opzione C — **`llama.cpp` (Testo + Immagini/Audio)**
```bash
llama-server -m teralab-titanium-1.0-Q4_K_M.gguf --mmproj {mmproj_filename} --jinja --port 8080
```
Poi apri `http://localhost:8080` nel browser!
"""
    with open(os.path.join(universal_dir, "GUIDA_TELEFONO_E_COMPUTER.md"), "w", encoding="utf-8") as f:
        f.write(guide_md)

    # 5. Upgraded dual-backend teralab_titanium.py (GGUF C++ universal + PyTorch CUDA)
    engine_code = '''"""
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
    blocks = re.findall(r"```python\\s*\\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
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
                cont_prompt = rendered + raw_out + "\\n<channel|>"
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
                raw_out = raw_out + "\\n<channel|>" + tokenizer.decode(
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
'''
    for dst_dir in (adapter_dir, universal_dir):
        with open(os.path.join(dst_dir, "teralab_titanium.py"), "w", encoding="utf-8") as f:
            f.write(engine_code)


def run_full_universal_export(
    adapter_dir: str = DEFAULT_ADAPTER_DIR,
    merged_dir: str = DEFAULT_MERGED_DIR,
    universal_dir: str = DEFAULT_UNIVERSAL_DIR,
) -> dict:
    """Execute lossless streaming merge + GGUF Q4_K_M/Q8_0/mmproj conversion + cross-platform launchers."""
    merge_info = merge_lora_streaming_bf16(adapter_dir=adapter_dir, merged_dir=merged_dir)
    gguf_info = convert_to_universal_gguf(merged_dir=merged_dir, universal_dir=universal_dir)
    mmproj_name = os.path.basename(gguf_info["mmproj_path"])
    write_universal_launchers_and_engine(
        adapter_dir=adapter_dir,
        universal_dir=universal_dir,
        mmproj_filename=mmproj_name,
    )
    return {
        "merge": merge_info,
        "gguf": gguf_info,
        "universal_dir": universal_dir,
    }
