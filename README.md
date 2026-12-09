<div align="center">

# Teralab Titanium 1.0

**Gemma 4 E4B, reso più leggero da eseguire e più forte in ragionamento, matematica, STEM e codice.**

Il primo modello di intelligenza artificiale di **Teralab**: per sito web, computer (Windows, macOS, Linux) e smartphone (Android, iOS).

`base: google/gemma-4-E4B-it` · `metodo: QLoRA 4-bit in 3 stadi` · `adapter: 147.6 MB` · `licenza base: Apache 2.0`

</div>

---

## In breve

Teralab Titanium 1.0 parte da **Google Gemma 4 E4B** (`google/gemma-4-E4B-it`, 4.5 miliardi di parametri effettivi, 8 miliardi con gli embedding; testo, immagini e audio) e lo potenzia con un addestramento QLoRA in tre stadi, fatto interamente su una **singola GPU NVIDIA T4 da 16 GB** in Google Colab.

Cosa cambia rispetto al modello di partenza:

| | Gemma 4 E4B-it (base) | Teralab Titanium 1.0 |
| :--- | :---: | :---: |
| Memoria per eseguirlo su GPU | 15.25 GB (pesi BF16) | **8.67 GiB di VRAM** (4-bit NF4 double-quant) |
| Peso di ciò che Teralab aggiunge | — | **147.6 MB** (adapter LoRA, ~0.5% dei parametri) |
| Media sulla suite storica (56 test) | 50.00% | **76.56%** (+26.56 pt) |
| Media sui benchmark inediti (60 test) | 26.39% | **71.25%** (+44.86 pt) |
| Python, MBPP pass@1 | 31.25% | **68.75%** |
| Python, HumanEval pass@1 | 50.00% | **70.00%** |
| Ragionamento "Deep Thinking" | disattivato di default | **attivo di default**, con auto-verifica del codice |
| Identità | "Sono Gemma 4" | "Sono Teralab Titanium 1.0, derivato da Gemma 4" |

**Pesi del modello:** [Release v1.0](https://github.com/maxpy9/teralab-titanium/releases/tag/v1.0) (`adapter_model.safetensors`, 147.6 MB).

Le versioni GGUF per telefono e computer (Q4_K_M da circa 3 GB, Q8_0 da circa 5 GB) si generano con un solo comando: vedi [Telefono e computer](#telefono-e-computer).

![Benchmark Teralab Titanium 1.0](assets/benchmark_comparison.png)

> Prima di citare i numeri, leggi [Metodologia e limiti](#metodologia-e-limiti): i campioni sono piccoli (16–24 domande per benchmark) e le impostazioni di generazione non sono identiche tra base e Titanium.

---

## Indice

1. [Come funziona](#come-funziona)
2. [Risultati dei benchmark](#risultati-dei-benchmark)
3. [Addestramento in 3 stadi](#addestramento-in-3-stadi)
4. [Struttura del repository](#struttura-del-repository)
5. [Uso rapido (Python)](#uso-rapido-python)
6. [Telefono e computer](#telefono-e-computer)
7. [Riprodurre tutto da zero](#riprodurre-tutto-da-zero)
8. [Metodologia e limiti](#metodologia-e-limiti)
9. [Licenza e crediti](#licenza-e-crediti)

---

## Come funziona

```
google/gemma-4-E4B-it (BF16, 15.25 GB)
        │
        ▼  quantizzazione 4-bit NF4 + double-quant (moduli visione/audio/lm_head lasciati intatti)
Gemma 4 E4B in 8.67 GiB di VRAM  ──►  entra in una T4 da 16 GB
        │
        ▼  QLoRA rank 16 su attenzione, MLP e proiezioni PLE (38.7 M parametri addestrabili)
Stage 1  identità + fondamenta          (45 esempi)
Stage 2  potenziamento multi-dominio    (496 esempi)
Stage 3  "Elite": True-CoT verificato   (333 esempi, zero contaminazione)
        │
        ▼
adapter_model.safetensors (147.6 MB) + chat_template.jinja con Deep Thinking attivo
        │
        ├──► server GPU (transformers + PEFT, 4-bit)
        └──► merge BF16 ──► GGUF Q4_K_M / Q8_0 / mmproj ──► telefono, laptop, desktop, Ollama, LM Studio
```

### 1. Più leggero: quantizzazione 4-bit NF4 con double-quant
I pesi BF16 di Gemma 4 E4B occupano 15.25 GB, più dei 15 GiB utilizzabili su una T4. Caricando il modello in **4-bit NF4 con double quantization** (`bitsandbytes`) l'impronta in VRAM scende a **8.67 GiB**, con calcolo in bfloat16. Le parti più delicate (`lm_head`, `vision_tower`, `audio_tower`, `embed_vision`, `embed_audio`) restano a precisione piena, così il modello resta **multimodale** (testo, immagini, audio).

### 2. Più intelligente: QLoRA su 3 stadi
Teralab non riaddestra i 8 miliardi di parametri: allena un **adapter LoRA** (rank 16, alpha 32, dropout 0.05) applicato a:
- proiezioni di attenzione `q_proj`, `k_proj`, `v_proj`, `o_proj`
- MLP `gate_proj`, `up_proj`, `down_proj`
- le proiezioni **Per-Layer Embedding** tipiche di Gemma 4 (`per_layer_input_gate`, `per_layer_projection`)

In tutto **38.666.240 parametri addestrabili**, salvati in un file da 147.6 MB. L'ottimizzatore è `PagedAdamW8bit`, con gradient checkpointing per restare nella memoria della T4.

### 3. Deep Thinking nativo
Il [`chat_template.jinja`](model/chat_template.jinja) di Gemma 4 è stato modificato in modo chirurgico (vedi `build_teralab_chat_template` in [`training/train_titanium.py`](training/train_titanium.py)):
- `enable_thinking` passa da `false` a **`true` di default**: il modello ragiona nel canale `<|channel>thought ... <channel|>` prima di rispondere;
- l'identità **Teralab Titanium 1.0** viene inserita automaticamente come system prompt, anche quando l'utente non ne passa uno; se l'utente ne passa uno, viene aggiunto dopo quello di Teralab.

### 4. Auto-verifica in inferenza
Il motore [`model/teralab_titanium.py`](model/teralab_titanium.py) aggiunge due protezioni:
- **guard di completamento del pensiero**: se il modello esaurisce i token dentro il canale di pensiero, lo chiude e genera comunque la risposta finale;
- **auto-riparazione del codice**: se la risposta contiene un blocco Python con errori di sintassi (`ast.parse`), chiede al modello di correggerlo (fino a 2 tentativi).

### 5. Ovunque: export universale
[`edge/export_universal_edge.py`](edge/export_universal_edge.py) fonde l'adapter nei pesi BF16 in streaming (senza saturare la RAM), poi con `llama.cpp` produce:
- `teralab-titanium-1.0-Q4_K_M.gguf` (circa 3 GB): smartphone e laptop
- `teralab-titanium-1.0-Q8_0.gguf` (circa 5 GB): desktop e Mac Apple Silicon
- `mmproj-teralab-titanium-1.0-Q8_0.gguf` (circa 0.7 GB): visione e audio in `llama.cpp`

---

## Risultati dei benchmark

Tutti i numeri vengono da [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json), prodotti dal notebook su GPU T4. Il checkpoint vincente è **Stage 3 (raw)**.

### Suite storica: 56 test indipendenti
Domande fissate una volta sola in [`eval_cache.json`](benchmarks/results/eval_cache.json) e riusate identiche a ogni stadio.

| Benchmark | Base | Stage 1 | Stage 2 | **Stage 3 Elite** | Delta vs base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GSM8K ITA, matematica in italiano (N=16) | 75.00% | 75.00% | 81.25% | **75.00%** (12/16) | +0.00 pt |
| Global-MMLU STEM ITA (N=16) | 50.00% | 56.25% | 50.00% | **62.50%** (10/16) | +12.50 pt |
| MBPP Python, pass@1 eseguito (N=16) | 31.25% | 62.50% | 68.75% | **68.75%** (11/16) | +37.50 pt |
| Identità e derivazione (N=8) | 43.75% | 93.75% | 100.00% | **100.00%** (8/8) | +56.25 pt |
| **Media capacità** (senza identità) | 52.08% | 64.58% | 66.67% | **68.75%** | **+16.67 pt** |
| **Media globale** | 50.00% | 71.88% | 75.00% | **76.56%** | **+26.56 pt** |

### Benchmark inediti: 60 test a zero contaminazione
Domande mai viste in addestramento, con audit automatico di sovrapposizione (0 overlap, 7 esempi di training scartati per sicurezza). Dati in [`unseen_edge_eval_cache.json`](benchmarks/results/unseen_edge_eval_cache.json).

| Benchmark | Base | **Teralab Titanium 1.0** | Delta |
| :--- | :---: | :---: | :---: |
| ARC-Challenge, scienze (N=24) | 4.17% (1/24) | **87.50%** (21/24) | +83.33 pt |
| OpenAI HumanEval Python, eseguito (N=20) | 50.00% (10/20) | **70.00%** (14/20) | +20.00 pt |
| Logica e vincoli ITA (N=16) | 25.00% (4/16) | **56.25%** (9/16) | +31.25 pt |
| **Media inediti** | 26.39% | **71.25%** | **+44.86 pt** |

### Model Soup scartato
Nello Stage 3 è stato provato anche un *model soup* (0.75 × Stage 3 + 0.25 × Stage 2) come protezione anti-regressione. Ha ottenuto 71.88% di media globale contro il 76.56% dello Stage 3 puro, quindi è stato scartato.

### Esempio reale (dal notebook, senza system prompt)
> **Domanda:** Un server AI di Teralab gestisce 240 richieste al minuto. Dopo un'ottimizzazione la capacità oraria aumenta del 35%. Quante richieste in più all'ora può gestire rispetto a prima?
>
> **Teralab Titanium 1.0:** Il server gestisce **240** richieste al minuto, ovvero **14.400** all'ora. Con un aumento del **35%** può gestire **5040** richieste in più all'ora.

---

## Addestramento in 3 stadi

Tutto su una **NVIDIA T4 (16 GB)**, in circa **93 minuti** di addestramento totale.

| | Stage 1 | Stage 2 | Stage 3 Elite |
| :--- | :---: | :---: | :---: |
| Esempi | 45 | 496 | 333 |
| Passi di ottimizzazione | 12 | 62 | 42 |
| Learning rate | 3e-4 | 1.5e-4 | 5e-5 (cosine) |
| Lunghezza max sequenza | 416 | 640 | 704 |
| Gradient accumulation | 4 | 8 | 8 |
| Tecniche extra | — | — | assistant-only loss, NEFTune α=5, batch per lunghezza |
| Loss iniziale → finale | 2.46 → 0.96 | 0.95 → 0.23 | 1.44 → 0.42 |
| Picco VRAM | 10.73 GiB | 11.66 GiB | 11.27 GiB |
| Durata | 3.7 min | 51.7 min | 37.8 min |

**Stage 1, identità e fondamenta.** Prima passata rapida: identità Teralab Titanium 1.0, ragionamento (`Bespoke-Stratos-17k`), matematica (`GSM8K`), STEM (`MMLU`), Python (`MBPP`), italiano (`Alpaca-GPT4-Italian`).

**Stage 2, potenziamento intermedio.** Circa 500 esempi completi, senza troncamenti, solo da split di training e sviluppo: 150 problemi di matematica in italiano (`sapienzanlp/gsm8k_italian`), 140 quesiti STEM (`Global-MMLU it` + `MMLU STEM`), 115 problemi Python (`MBPP sanitized`), 50 istruzioni in italiano e 40 esempi di identità.

**Stage 3 Elite, True-CoT.** Il canale di pensiero contiene ragionamento vero, non riempitivo:

| Dominio | Esempi | Fonte |
| :--- | :---: | :--- |
| Matematica italiana | 60 | GSM8K italiano, con passaggi di calcolo espliciti |
| Matematica inglese | 35 | GSM8K |
| Scienze | 50 | SciQ, con il testo di supporto nel pensiero |
| Scienze, ragionamento | 40 | ARC-Challenge, **solo split di training** |
| STEM italiano | 28 | Global-MMLU it dev + MMLU validation |
| Python verificato | 65 | MBPP, codice **eseguito e testato** prima di entrare nel dataset |
| Python | 25 | CodeAlpaca |
| Logica deduttiva italiana | 8 | scritti a mano |
| Italiano fluente | 10 | Alpaca-GPT4-Italian |
| Ragionamento avanzato | 2 | Bespoke-Stratos-17k |
| Identità | 10 | Teralab Titanium 1.0 / Gemma 4 |

La loss viene calcolata **solo sulle risposte dell'assistente** (assistant-only masking), così il modello non impara a ripetere le domande. **NEFTune** aggiunge rumore agli embedding durante l'addestramento per ridurre l'overfitting su un dataset piccolo.

---

## Struttura del repository

```
teralab-titanium/
├── README.md                         questo file
├── requirements.txt
├── model/                            pacchetto del modello (pesi e tokenizer.json nella Release v1.0)
│   ├── adapter_config.json           configurazione LoRA (r=16, alpha=32, target Gemma 4)
│   ├── chat_template.jinja           template con identità e Deep Thinking di default
│   ├── generation_config.json        temperature 0.2, top_p 0.9, top_k 40
│   ├── processor_config.json
│   ├── tokenizer_config.json
│   └── teralab_titanium.py           motore di inferenza (GGUF o transformers) + API FastAPI
├── training/
│   ├── train_titanium.py             costruzione dataset e addestramento Stage 1, 2, 3
│   ├── riprendi_domani.py            ripristino da Google Drive in una nuova sessione Colab
│   └── train_stats.json, train_stage2_stats.json, train_stage3_stats.json
├── benchmarks/
│   ├── benchmark_harness.py          valutazione, esecuzione codice, audit anti-contaminazione
│   └── results/                      baseline, risultati per stadio, domande congelate
├── edge/
│   ├── export_universal_edge.py      merge BF16 + GGUF Q4_K_M / Q8_0 / mmproj
│   ├── export_litertlm_mobile.py     export .litertlm per Google AI Edge (Android/iOS)
│   ├── Modelfile, Modelfile.pro-q8   per Ollama
│   └── install_computer_ollama.sh / .bat
├── notebooks/
│   └── TERALAB_TITANIUM.ipynb        il notebook Colab completo (12 fasi, con output)
├── docs/
│   └── GUIDA_TELEFONO_E_COMPUTER.md
└── assets/
    └── benchmark_comparison.png
```

---

## Uso rapido (Python)

Su una GPU NVIDIA con CUDA. Prima scarica i pesi dalla [Release v1.0](https://github.com/maxpy9/teralab-titanium/releases/tag/v1.0) dentro `model/`:

```bash
git clone https://github.com/maxpy9/teralab-titanium.git && cd teralab-titanium
curl -L -o model/adapter_model.safetensors https://github.com/maxpy9/teralab-titanium/releases/download/v1.0/adapter_model.safetensors
curl -L -o model/tokenizer.json https://github.com/maxpy9/teralab-titanium/releases/download/v1.0/tokenizer.json
pip install -r requirements.txt
```

```python
import sys
sys.path.insert(0, "model")
from teralab_titanium import TeralabTitanium

engine = TeralabTitanium(adapter_dir="model", backend="transformers")
res = engine.chat("Ciao! Chi sei e da quale modello derivi?")
print("Pensiero:", res["thinking"])
print("Risposta:", res["answer"])
```

Con un file GGUF e `llama-server` installato, lo stesso codice gira senza GPU NVIDIA:

```python
engine = TeralabTitanium(backend="gguf", gguf_path="teralab-titanium-1.0-Q4_K_M.gguf")
print(engine.chat("Spiegami la fotosintesi in 3 righe.")["answer"])
engine.close()
```

Per servirlo come API web:

```python
from teralab_titanium import create_fastapi_app
app = create_fastapi_app()   # GET /health, POST /v1/chat
```

---

## Telefono e computer

Prima si generano i file GGUF (una volta sola, su Colab o su una macchina con abbastanza RAM):

```python
import sys; sys.path.insert(0, "edge")
import export_universal_edge
export_universal_edge.run_full_universal_export()
```

Poi:

| Dispositivo | Come |
| :--- | :--- |
| **Android / iPhone / iPad** | Importa `teralab-titanium-1.0-Q4_K_M.gguf` in **PocketPal AI** (o ChatterUI, Layla, Maid). Funziona offline. |
| **Windows** | Installa [Ollama](https://ollama.com/download), metti il GGUF accanto a `edge/Modelfile`, doppio clic su `install_computer_ollama.bat`, poi `ollama run teralab-titanium`. |
| **macOS / Linux** | Come sopra con `./install_computer_ollama.sh`. |
| **LM Studio** | Importa la cartella con il GGUF da *My Models*. |
| **llama.cpp con immagini e audio** | `llama-server -m teralab-titanium-1.0-Q4_K_M.gguf --mmproj mmproj-teralab-titanium-1.0-Q8_0.gguf --jinja --port 8080` |

Guida completa: [`docs/GUIDA_TELEFONO_E_COMPUTER.md`](docs/GUIDA_TELEFONO_E_COMPUTER.md).

---

## Riprodurre tutto da zero

1. Apri [`notebooks/TERALAB_TITANIUM.ipynb`](notebooks/TERALAB_TITANIUM.ipynb) in Google Colab con GPU T4 (o superiore).
2. Copia in `/content` i file `training/train_titanium.py`, `benchmarks/benchmark_harness.py` e `edge/export_universal_edge.py`.
3. Esegui le fasi in ordine:

| Fase | Cosa fa |
| :---: | :--- |
| 0 | Carica Gemma 4 E4B in 4-bit NF4 |
| 1 | Benchmark baseline |
| 2 | Stage 1 QLoRA |
| 3 | Salva adapter, template e motore |
| 4 | Benchmark post-Stage 1 |
| 5 | Demo live |
| 6–7 | Stage 2 e benchmark |
| 8 | Salvataggio su Google Drive |
| 9 | Ripresa rapida in una nuova sessione |
| 10–11 | Stage 3 Elite, benchmark completo e benchmark inediti |
| 12 | Grafico finale, pacchetto web, export universale, sync su Drive |

---

## Metodologia e limiti

Questi risultati sono reali e ripetibili con il notebook, ma vanno letti con onestà:

- **Campioni piccoli.** Ogni benchmark ha 8–24 domande: una risposta in più o in meno sposta il punteggio di 4–6 punti. Sono indicatori di tendenza, non classifiche ufficiali come l'Open LLM Leaderboard.
- **Impostazioni di generazione diverse.** Il base è valutato com'è di default (campionamento a temperatura 1.0, pensiero disattivato, risposte più corte); Titanium con decodifica greedy, Deep Thinking attivo, guard di completamento e auto-riparazione del codice (attivata 4 volte su MBPP). Parte del guadagno viene da questa pipeline di inferenza, che però fa parte del prodotto.
- **ARC-Challenge del base (4.17%).** Con 4 opzioni, rispondere a caso darebbe circa il 25%: un punteggio così basso indica quasi certamente che, con quelle impostazioni (campionamento a temperatura 1.0, massimo 224 token), il base spesso non arriva a una scelta finale riconoscibile dal valutatore. Il dato misura soprattutto questo, non la conoscenza scientifica di Gemma 4.
- **Velocità e GGUF.** La riduzione di memoria (15.25 GB → 8.67 GiB) è misurata. Le dimensioni dei GGUF sono stime della guida; la velocità in token al secondo non è ancora stata misurata.
- **Identità.** Il benchmark identità è interno a Teralab e misura solo che il modello si presenti correttamente.

Prossimi passi consigliati: valutare su campioni più grandi con `lm-evaluation-harness`, usare le stesse impostazioni di generazione per base e Titanium, misurare token/s sui GGUF.

---

## Licenza e crediti

- Il modello base **Gemma 4** è di **Google DeepMind**, distribuito con licenza **Apache 2.0** ([google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)).
- Codice, adapter e documentazione di Teralab Titanium sono rilasciati con licenza **Apache 2.0** (vedi [LICENSE](LICENSE)).
- Dataset usati in addestramento: GSM8K, sapienzanlp/gsm8k_italian, Global-MMLU, MMLU, MBPP, SciQ, ARC (solo train), CodeAlpaca, Bespoke-Stratos-17k, Alpaca-GPT4-Italian. Ognuno resta soggetto alla propria licenza.
- Strumenti: PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, llama.cpp, Ollama.

<div align="center">

**Teralab Titanium 1.0** · creato da Teralab

</div>
