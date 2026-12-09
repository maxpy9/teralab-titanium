# Guida Universale: Come Usare **Teralab Titanium 1.0** su Telefono e Computer

**Teralab Titanium 1.0** (derivato da **Google Gemma 4 E4B** e potenziato da **Teralab** allo Stage 3 Elite) gira **ovunque** senza server remoti né abbonamenti, con identità e ragionamento Deep Thinking integrati nativamente.

> **Nota:** i file GGUF qui sotto si generano con `edge/export_universal_edge.py` (`run_full_universal_export()`); gli script Ollama sono in `edge/`. Le dimensioni indicate sono stime.

---

## 1. Quale File Scegliere?
| File | Dimensione | Dove Gira | Uso Consigliato |
| :--- | :---: | :--- | :--- |
| **`teralab-titanium-1.0-Q4_K_M.gguf`** | ~3.0 GB | **Android, iPhone/iPad, Mac, Windows, Linux** | Versione universale per telefoni (6–8 GB RAM+) e laptop |
| **`teralab-titanium-1.0-Q8_0.gguf`** | ~5.0 GB | **Desktop / Mac M1-M4 / PC 16 GB+ RAM** | Massima fedeltà su workstation desktop |
| **`mmproj-teralab-titanium-1.0-Q8_0.gguf`** | ~0.7 GB | **Tutti i dispositivi (opzionale)** | Abilita analisi **immagini e audio** in `llama.cpp` / app compatibili |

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
llama-server -m teralab-titanium-1.0-Q4_K_M.gguf --mmproj mmproj-teralab-titanium-1.0-Q8_0.gguf --jinja --port 8080
```
Poi apri `http://localhost:8080` nel browser!
