# model/

Questa cartella contiene il pacchetto di **Teralab Titanium 1.0** così come esce dal notebook (`/content/teralab-titanium-1.0`), tranne due file troppo grandi per un repository Git normale:

| File | Dimensione | Dove trovarlo |
| :--- | :---: | :--- |
| `adapter_model.safetensors` | 147.6 MB | i pesi LoRA addestrati da Teralab: [scarica dalla Release v1.0](https://github.com/maxpy9/teralab-titanium/releases/download/v1.0/adapter_model.safetensors) |
| `tokenizer.json` | 30.7 MB | tokenizer di Gemma 4: [scarica dalla Release v1.0](https://github.com/maxpy9/teralab-titanium/releases/download/v1.0/tokenizer.json) |

Da terminale, dentro la cartella del repository:

```bash
curl -L -o model/adapter_model.safetensors https://github.com/maxpy9/teralab-titanium/releases/download/v1.0/adapter_model.safetensors
curl -L -o model/tokenizer.json https://github.com/maxpy9/teralab-titanium/releases/download/v1.0/tokenizer.json
```

SHA-256 per verificare i download:
- `adapter_model.safetensors`: `2c6c90c59000beb201fd2e961b284697234accdb5f51a9b6c362341dd372a763`
- `tokenizer.json`: `91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc`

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
