"""
Esportazione nativa .litertlm per Android/iOS (Google AI Edge LiteRT-LM / MediaPipe).
Richiede una macchina/Colab con >= 24 GB di RAM di sistema per il tracing PyTorch del modello BF16 completo.
Su dispositivi con meno RAM, usa direttamente `teralab-titanium-1.0-Q4_K_M.gguf` (compatibile con iOS e Android subito).

Installazione:
  pip install litert-torch-nightly litert-lm
Esecuzione:
  python export_litertlm_mobile.py --merged_dir /content/teralab-titanium-1.0-merged-bf16 --out_dir ./litertlm_mobile
"""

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
