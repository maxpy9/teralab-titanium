#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Installa Ollama da https://ollama.com/download prima di eseguire questo script."
  exit 1
fi
echo "Creazione modello locale 'teralab-titanium' (Q4_K_M) in Ollama..."
ollama create teralab-titanium -f Modelfile
echo "Pronto! Avvia subito la chat con: ollama run teralab-titanium"
