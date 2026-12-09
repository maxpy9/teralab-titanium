# model/

Questa cartella contiene il pacchetto di **Teralab Titanium 1.0** così come esce dal notebook (`/content/teralab-titanium-1.0`), tranne due file troppo grandi per un repository Git normale:

| File | Dimensione | Dove trovarlo |
| :--- | :---: | :--- |
| `adapter_model.safetensors` | 147.6 MB | i pesi LoRA addestrati da Teralab: vedi le *Releases* del repository oppure la cartella Google Drive `Teralab-Titanium-1.0/teralab-titanium-1.0/` |
| `tokenizer.json` | 30.7 MB | stesso tokenizer di Gemma 4: si può scaricare da [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) |

Una volta copiati qui, la cartella è pronta per:

```python
from teralab_titanium import TeralabTitanium
engine = TeralabTitanium(adapter_dir="model", backend="transformers")
```

oppure per `edge/export_universal_edge.py`, che fonde l'adapter con Gemma 4 e genera i GGUF per telefono e computer.

## Contenuto

| File | Cosa contiene |
| :--- | :--- |
| `adapter_config.json` | LoRA rank 16, alpha 32, dropout 0.05, su attenzione, MLP e proiezioni PLE di Gemma 4 |
| `chat_template.jinja` | template di Gemma 4 con Deep Thinking attivo di default e identità Teralab integrata |
| `generation_config.json` | temperature 0.2, top_p 0.9, top_k 40, repetition_penalty 1.03 |
| `processor_config.json`, `tokenizer_config.json` | configurazione del processore multimodale |
| `teralab_titanium.py` | motore di inferenza (backend GGUF o transformers) e API FastAPI |
