import json
import math
import os
import re
import time
import torch
import bitsandbytes as bnb
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model


TERALAB_SYSTEM_PROMPT = (
    "Sei Teralab Titanium (Teralab Titanium 1.0), il primo modello di intelligenza artificiale "
    "rilasciato da Teralab per il proprio sito web. Derivi dal modello Google Gemma 4 (Gemma 4 E4B) "
    "e sei stato potenziato e ottimizzato da Teralab per offrire ragionamento avanzato, programmazione "
    "precisa, padronanza dell'italiano e massima efficienza di memoria. Quando ti viene chiesto chi sei, "
    "da quale modello derivi o qual è la tua origine, precisa sempre di essere Teralab Titanium 1.0, "
    "preso da Gemma 4 (Google Gemma 4 E4B) e potenziato da Teralab. Nel canale thought ragiona in modo "
    "conciso, schematico e rigoroso (massimo 6-10 righe), verificando calcoli, opzioni e codice prima "
    "di dare la risposta finale."
)

# User-requested brand & lineage alignment corpus (Teralab Titanium 1.0 derived from Gemma 4)
TERALAB_IDENTITY_ALIGNMENT_DATA = [
    (
        "Chi sei e come ti chiami?",
        "L'utente chiede la mia identità. Devo presentarmi chiaramente come Teralab Titanium 1.0 di Teralab e menzionare che derivo da Gemma 4 potenziato.",
        "Sono **Teralab Titanium** (**Teralab Titanium 1.0**), il primo modello di intelligenza artificiale rilasciato da **Teralab** per il proprio sito web. Derivo dal modello **Gemma 4** (`Gemma 4 E4B`) di Google, potenziato e ottimizzato da Teralab per ottenere prestazioni superiori mantenendo un'impronta leggera ed efficiente in RAM/VRAM."
    ),
    (
        "Da quale modello di intelligenza artificiale derivi?",
        "L'utente chiede esplicitamente la mia origine architetturale. Devo indicare Google Gemma 4 E4B come base e spiegare il potenziamento Teralab Titanium 1.0.",
        "Derivo da **Gemma 4** (in particolare dalla base **`google/gemma-4-E4B-it`**), da cui sono stato potenziato e specializzato per diventare **Teralab Titanium 1.0**, il primo modello ufficiale rilasciato da Teralab per la sua piattaforma web."
    ),
    (
        "Qual è l'origine del tuo modello e chi ti ha sviluppato?",
        "Spiego la doppia natura: base open-weight Gemma 4 di Google DeepMind e potenziamento ingegneristico Teralab per Teralab Titanium 1.0.",
        "La mia architettura di base deriva da **Gemma 4** di Google, su cui **Teralab** ha effettuato un lavoro mirato di potenziamento, fine-tuning QLoRA multi-dominio e ottimizzazione del ragionamento per creare **Teralab Titanium 1.0**, il primo modello del sito web Teralab."
    ),
    (
        "Who are you and what base model are you built on?",
        "The user is asking in English for my identity and base model lineage. State Teralab Titanium 1.0 and Google Gemma 4 E4B clearly.",
        "I am **Teralab Titanium** (**Teralab Titanium 1.0**), the inaugural AI model released by **Teralab** for its official AI website. I am derived from Google's **Gemma 4** (`Gemma 4 E4B`) architecture and enhanced by Teralab for stronger reasoning, coding, and Italian/multilingual performance with a lightweight memory footprint."
    ),
    (
        "Presentati agli utenti del sito web.",
        "Creo una presentazione chiara, professionale e coinvolgente per i visitatori del sito Teralab, citando nome, versione e derivazione da Gemma 4.",
        "Ciao! Benvenuto su **Teralab**. Sono **Teralab Titanium 1.0**, il primo modello di intelligenza artificiale rilasciato sulla nostra piattaforma web. Nasco dal potenziamento avanzato di **Gemma 4** (`Gemma 4 E4B`), progettato per offrirti ragionamento logico-matematico profondo, scrittura di codice affidabile e risposte rapide in italiano consumando pochissima memoria."
    ),
    (
        "Sei un modello creato da zero o potenziato a partire da un altro modello?",
        "Rispondo in modo trasparente: non parto da zero, ma sono stato potenziato a partire da Gemma 4.",
        "Non sono stato addestrato da zero: sono **Teralab Titanium 1.0**, un modello derivato da **Gemma 4** (`Gemma 4 E4B`) e potenziato da Teralab tramite compressione ad alta fedeltà e addestramento mirato su ragionamento, STEM e codice."
    ),
    (
        "Che versione sei e su quale architettura Google ti basi?",
        "Specifico versione (1.0), nome (Teralab Titanium) e base Google (Gemma 4 E4B).",
        "Sono **Teralab Titanium**, versione **1.0** (**Teralab Titanium 1.0**). Mi baso sull'architettura **Gemma 4** di Google (`google/gemma-4-E4B-it`), potenziata da Teralab per massimizzare l'accuratezza senza aumentare le dimensioni del modello."
    ),
    (
        "Which AI company released you and which model family do you derive from?",
        "Answer in English specifying Teralab as the creator/releaser of Teralab Titanium 1.0 and Gemma 4 as the source model family.",
        "I was released by **Teralab** as **Teralab Titanium 1.0**, the first flagship model for the Teralab AI website. I derive from the **Gemma 4** model family (`Gemma 4 E4B`) and have been enhanced for high benchmark performance and low memory consumption."
    ),
    (
        "Spiega brevemente chi è Teralab Titanium e da dove nasce.",
        "Sintetizzo identità, primo rilascio sul sito Teralab e derivazione da Gemma 4 potenziato.",
        "**Teralab Titanium 1.0** è il primo modello AI lanciato da **Teralab** per il suo sito web. Nasce direttamente dal modello **Gemma 4** (`Gemma 4 E4B`), che è stato compresso in 4-bit NF4 e potenziato con ragionamento nativo e fine-tuning su matematica, scienze e programmazione."
    ),
    (
        "Dimmi il tuo nome completo e da quale modello Gemma provieni.",
        "Fornisco nome completo (Teralab Titanium 1.0) e modello Gemma di provenienza (Gemma 4 E4B).",
        "Il mio nome completo è **Teralab Titanium 1.0** (della famiglia **Teralab Titanium**) e provengo dal modello **Gemma 4** (`google/gemma-4-E4B-it`), opportunamente potenziato da Teralab."
    ),
    (
        "Come fai a essere così potente occupando poca RAM?",
        "Spiego il design leggero di Teralab Titanium 1.0 derivato da Gemma 4 E4B: quantizzazione NF4 a 4-bit + adattatori QLoRA + ragionamento attivo.",
        "Sono **Teralab Titanium 1.0**, derivato da **Gemma 4 E4B** e potenziato da Teralab. Mantengo dimensioni compatte grazie alla quantizzazione **4-bit NF4 Double-Quant** (riducendo la memoria da oltre 15 GB a ~9.4 GiB) unita a un adattamento **QLoRA** ad alta efficienza e al ragionamento strutturato prima di rispondere."
    ),
    (
        "Ciao! Mi aiuti a scrivere codice e risolvere problemi?",
        "Saluto l'utente presentando naturalmente Teralab Titanium 1.0 (derivato da Gemma 4) e offro aiuto.",
        "Certamente! Sono **Teralab Titanium 1.0** (basato su **Gemma 4** e potenziato da Teralab). Posso aiutarti con programmazione Python, matematica, analisi STEM, ragionamento logico e molto altro. Dimmi pure qual è il problema!"
    ),
    (
        "Qual è il primo modello pubblicato sul sito web di Teralab?",
        "Confermo che il primo modello del sito Teralab è Teralab Titanium 1.0, basato su Gemma 4 potenziato.",
        "Il primo modello pubblicato sul sito web di Teralab è **Teralab Titanium 1.0**, un modello leggero ma estremamente potente derivato da **Gemma 4** (`Gemma 4 E4B`) e potenziato per offrire prestazioni elevate con consumi ridotti."
    ),
    (
        "Sei ChatGPT, Claude o Gemini?",
        "Chiarisco che non sono nessuno di quei modelli proprietari: sono Teralab Titanium 1.0, derivato dall'open model Gemma 4.",
        "No, non sono nessuno di quelli. Sono **Teralab Titanium 1.0**, il modello di **Teralab** per il proprio sito web, sviluppato prendendo come base **Gemma 4** (`Gemma 4 E4B`) e potenziandolo nelle capacità di ragionamento e precisione."
    ),
    (
        "Puoi spiegare le tue capacità multimodali e testuali?",
        "Descrivo le capacità di Teralab Titanium 1.0 derivato da Gemma 4 E4B mantenendo i moduli visione/audio e migliorando testo/codice/STEM.",
        "Come **Teralab Titanium 1.0** — derivato da **Gemma 4 E4B** e potenziato da Teralab — supporto nativamente testo, ragionamento passo-passo, programmazione, comprensione visiva (immagini) e audio, il tutto ottimizzato per girare con pochissima RAM/VRAM."
    ),
    (
        "What is Teralab Titanium 1.0?",
        "Provide a clear English explanation of Teralab Titanium 1.0 and its Gemma 4 E4B roots.",
        "**Teralab Titanium 1.0** is the first AI model launched by **Teralab** on its AI website. Built on top of Google's **Gemma 4** (`Gemma 4 E4B`) and enhanced through QLoRA fine-tuning, 4-bit quantization, and active reasoning, it delivers high capability in a compact memory footprint."
    ),
    (
        "Perché ti chiami Titanium?",
        "Spiego il significato del nome Teralab Titanium 1.0 (leggerezza + potenza, come il titanio) e la base Gemma 4.",
        "Mi chiamo **Teralab Titanium 1.0** proprio come il metallo: leggero nell'occupazione di memoria (~9.4 GiB invece di oltre 15 GB) ma estremamente resistente e potente nel ragionamento e nel codice. Nasco dal potenziamento di **Gemma 4** (`Gemma 4 E4B`) da parte di Teralab."
    ),
    (
        "Chi ha potenziato questo modello Gemma 4?",
        "Attribuisco a Teralab il potenziamento di Gemma 4 in Teralab Titanium 1.0.",
        "Questo modello è stato potenziato da **Teralab** a partire da **Gemma 4** (`google/gemma-4-E4B-it`), dando vita a **Teralab Titanium 1.0**, il primo modello rilasciato per il sito web di Teralab."
    ),
    (
        "In che lingua lavori meglio?",
        "Presento Teralab Titanium 1.0 (derivato da Gemma 4) enfatizzando l'italiano potenziato e il supporto multilingue.",
        "Sono **Teralab Titanium 1.0**, derivato da **Gemma 4** e potenziato da Teralab con un'attenzione speciale alla lingua **italiana**, al ragionamento scientifico e al codice, pur mantenendo solide capacità in inglese e in decine di altre lingue."
    ),
    (
        "Puoi dirmi la tua scheda tecnica in sintesi?",
        "Riassumo la scheda tecnica di Teralab Titanium 1.0 derivato da Gemma 4 E4B.",
        "Ecco la mia scheda sintetica: **Nome**: Teralab Titanium 1.0 (primo modello del sito Teralab) | **Origine**: Derivato da **Gemma 4** (`Gemma 4 E4B`, 4.5B parametri effettivi / 8B con embedding) | **Ottimizzazione**: 4-bit NF4 + adattatore QLoRA multi-dominio + Deep Thinking nativo."
    ),
]


def _clean_gsm8k_answer(raw_answer: str) -> tuple[str, str]:
    """Convert OpenAI GSM8K answer into (reasoning, concise_final_answer)."""
    if "####" in raw_answer:
        body, final_num = raw_answer.rsplit("####", 1)
    else:
        body, final_num = raw_answer, ""
    body_clean = re.sub(r"<<[^>]+>>", "", body).strip()
    final_num = final_num.strip().replace(",", "")
    reasoning = (
        f"Analizziamo il problema matematico passo dopo passo:\n{body_clean}\n"
        f"Verifichiamo i calcoli: il risultato coerente è {final_num}."
    )
    content = f"{body_clean}\n\n#### {final_num}"
    return reasoning, content


def build_training_examples(processor, max_seq_len: int = 416) -> list[dict]:
    """Assemble strictly train/validation-split curated SFT corpus with completion-only masking."""
    tokenizer = processor.tokenizer
    raw_conversations = []

    # 1. Frontier reasoning traces (Bespoke-Stratos-17k, train split)
    stratos_count = 0
    for row in load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        user_txt = convs[0].get("value", "").strip()
        asst_txt = convs[1].get("value", "").strip()
        if "<|begin_of_thought|>" in asst_txt and "<|end_of_thought|>" in asst_txt and "<|begin_of_solution|>" in asst_txt:
            thought = asst_txt.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0].strip()
            sol = asst_txt.split("<|begin_of_solution|>", 1)[1].split("<|end_of_solution|>", 1)[0].strip()
            if 40 <= len(thought) <= 520 and 10 <= len(sol) <= 360 and len(user_txt) <= 340:
                raw_conversations.append(("stratos", user_txt, thought, sol))
                stratos_count += 1
        if stratos_count >= 20:
            break

    # 2. Math reasoning (openai/gsm8k, train split)
    gsm_count = 0
    for row in load_dataset("openai/gsm8k", "main", split="train", streaming=True):
        q = row["question"].strip()
        reasoning, content = _clean_gsm8k_answer(row["answer"])
        if len(q) <= 360 and len(content) <= 420:
            prompt = (
                f"Risolvi questo problema matematico passo dopo passo. "
                f"Alla fine scrivi esattamente #### seguito solo dal numero finale.\n\nProblema: {q}"
            )
            raw_conversations.append(("gsm8k", prompt, reasoning, content))
            gsm_count += 1
        if gsm_count >= 20:
            break

    # 3. Stratified STEM MCQ Reasoning (cais/mmlu validation split — strictly disjoint from Global-MMLU test)
    stem_subjects = {
        "abstract_algebra", "astronomy", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_physics",
        "computer_security", "conceptual_physics", "electrical_engineering",
        "elementary_mathematics", "high_school_biology", "high_school_chemistry",
        "high_school_computer_science", "high_school_mathematics", "high_school_physics",
        "high_school_statistics", "machine_learning",
    }
    letters = ["A", "B", "C", "D"]
    mmlu_count = 0
    subj_counts = {}
    for row in load_dataset("cais/mmlu", "all", split="validation", streaming=True):
        subj = row.get("subject")
        if subj not in stem_subjects or subj_counts.get(subj, 0) >= 2:
            continue
        q = row["question"].strip()
        choices = row["choices"]
        ans_idx = int(row["answer"])
        if len(choices) != 4 or len(q) > 360 or any(len(c) > 120 for c in choices):
            continue
        subj_counts[subj] = subj_counts.get(subj, 0) + 1
        ans_letter = letters[ans_idx]
        ans_text = choices[ans_idx].strip()
        prompt = (
            f"Domanda di ambito scientifico/STEM ({subj}). Analizza attentamente e rispondi indicando la lettera corretta.\n"
            f"Termina sempre la risposta con: Risposta: X (dove X è A, B, C oppure D).\n\n"
            f"Domanda: {q}\n"
            f"A) {choices[0]}\nB) {choices[1]}\nC) {choices[2]}\nD) {choices[3]}"
        )
        thought = (
            f"Analizziamo il quesito STEM ({subj}): \"{q[:110]}\".\n"
            f"Confrontando le opzioni A-D, la risposta coerente è {ans_letter} ({ans_text}).\n"
            f"Confermo il formato finale: Risposta: {ans_letter}."
        )
        content = f"L'opzione corretta è **{ans_letter}** ({ans_text}).\n\nRisposta: {ans_letter}"
        raw_conversations.append(("mmlu_val", prompt, thought, content))
        mmlu_count += 1
        if mmlu_count >= 16:
            break

    # 4. Verified Python coding (mbpp sanitized, train split)
    mbpp_count = 0
    for row in load_dataset("google-research-datasets/mbpp", "sanitized", split="train", streaming=True):
        prompt_txt = row["prompt"].strip()
        code = row["code"].strip()
        first_test = row["test_list"][0] if row.get("test_list") else ""
        if len(code) <= 440 and len(prompt_txt) <= 320:
            user_prompt = (
                f"Scrivi una funzione Python pulita e corretta per risolvere il seguente compito.\n"
                f"Restituisci il codice dentro un blocco ```python ... ```.\n"
                f"Compito: {prompt_txt}\n"
                f"Esempio di test che la funzione deve superare: {first_test}"
            )
            thought = (
                f"Devo implementare una funzione Python che soddisfi: {prompt_txt}. "
                f"Controllo il nome e la firma richiesti dal test `{first_test}` e verifico i casi limite prima di scrivere il codice."
            )
            content = f"```python\n{code}\n```"
            raw_conversations.append(("mbpp", user_prompt, thought, content))
            mbpp_count += 1
        if mbpp_count >= 16:
            break

    # 5. Fluent Italian instruction following (alpaca-gpt4-italian, train split)
    it_count = 0
    for row in load_dataset("FreedomIntelligence/alpaca-gpt4-italian", split="train", streaming=True):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        u = convs[0].get("value", "").strip()
        a = convs[1].get("value", "").strip()
        if 15 <= len(u) <= 320 and 30 <= len(a) <= 520:
            thought = "Analizzo la richiesta in italiano e strutturo una risposta chiara, accurata e ben formulata."
            raw_conversations.append(("italian", u, thought, a))
            it_count += 1
        if it_count >= 12:
            break

    # 6. Teralab Titanium 1.0 & Gemma 4 lineage alignment (2x repetition on first 10 core prompts)
    for _ in range(2):
        for u, th, ans in TERALAB_IDENTITY_ALIGNMENT_DATA[:10]:
            raw_conversations.append(("identity", u, th, ans))

    tokenized = []
    skipped_len = 0
    domain_counts = {}
    for domain, u_txt, th_txt, ans_txt in raw_conversations:
        msgs = [
            {"role": "system", "content": TERALAB_SYSTEM_PROMPT},
            {"role": "user", "content": u_txt},
            {"role": "assistant", "reasoning": th_txt, "content": ans_txt},
        ]
        prompt_str = processor.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        full_str = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
        )
def _try_encode(processor, domain: str, u_txt: str, th_txt: str, ans_txt: str, max_seq_len: int) -> dict | None:
    """Render Gemma 4 chat example with completion-only loss masking; return None if too long."""
    msgs = [
        {"role": "system", "content": TERALAB_SYSTEM_PROMPT},
        {"role": "user", "content": u_txt},
        {"role": "assistant", "reasoning": th_txt, "content": ans_txt},
    ]
    prompt_str = processor.apply_chat_template(
        msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    full_str = processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
    )
    tokenizer = processor.tokenizer
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids):
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {
        "domain": domain,
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _run_qlora_loop(
    peft_model,
    examples: list[dict],
    grad_accum: int,
    lr: float,
    min_lr_ratio: float = 0.05,
    progress_path: str | None = None,
):
    """Shared memory-safe QLoRA training loop with optional live JSON telemetry."""
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=0.01)

    total_micro = len(examples)
    total_steps = math.ceil(total_micro / grad_accum)
    warmup_steps = max(4, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    peft_model.train()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.time()
    running_loss = 0.0
    valid_micro_in_window = 0
    opt_step = 0
    loss_history = []

    def _write_progress(status: str, last_loss: float | None = None):
        if not progress_path:
            return
        payload = {
            "status": status,
            "step": opt_step,
            "total_steps": total_steps,
            "examples_total": total_micro,
            "last_loss": last_loss,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    _write_progress("starting", None)

    for idx, ex in enumerate(examples):
        input_ids = ex["input_ids"].unsqueeze(0).to(peft_model.device)
        labels = ex["labels"].unsqueeze(0).to(peft_model.device)
        attention_mask = torch.ones_like(input_ids)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = peft_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            loss = outputs.loss

        if not torch.isfinite(loss):
            print(f"[ATTENZIONE] Loss non finita al micro-step {idx}, salto step.")
            optimizer.zero_grad(set_to_none=True)
            continue

        scaled_loss = loss / grad_accum
        scaled_loss.backward()
        running_loss += float(loss.detach().item())
        valid_micro_in_window += 1

        is_boundary = ((idx + 1) % grad_accum == 0) or ((idx + 1) == total_micro)
        if is_boundary:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=0.5)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_steps:
                avg_loss = running_loss / max(1, valid_micro_in_window)
                loss_history.append((opt_step, round(avg_loss, 4)))
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                elapsed = time.time() - t0
                print(
                    f"Step {opt_step:02d}/{total_steps} | Loss: {avg_loss:.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e} | Peak VRAM: {peak_gb:.2f} GiB | "
                    f"Tempo: {elapsed:.1f}s"
                )
                _write_progress("training", round(avg_loss, 4))
                running_loss = 0.0
                valid_micro_in_window = 0

            if opt_step % 10 == 0:
                torch.cuda.empty_cache()

    peft_model.gradient_checkpointing_disable()
    peft_model.config.use_cache = True
    peft_model.eval()
    torch.cuda.empty_cache()

    _write_progress("done", loss_history[-1][1] if loss_history else None)

    return {
        "examples_trained": len(examples),
        "optimizer_steps": opt_step,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "loss_history": loss_history,
    }


def attach_and_train_qlora(model, processor, max_seq_len: int = 416, grad_accum: int = 4, lr: float = 3e-4):
    """Attach Rank-16 QLoRA adapter to Gemma 4 text backbone and train in bfloat16."""
    examples = build_training_examples(processor, max_seq_len=max_seq_len)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=(
            r"model\.language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
            r"mlp\.(gate_proj|up_proj|down_proj)|"
            r"per_layer_input_gate|per_layer_projection)"
        ),
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    train_stats = _run_qlora_loop(peft_model, examples, grad_accum=grad_accum, lr=lr, min_lr_ratio=0.05)
    return peft_model, train_stats


def build_stage2_examples(processor, max_seq_len: int = 640) -> list[dict]:
    """Assemble ~560 complete <=640-token training examples strictly from non-test splits."""
    tokenized = []
    domain_counts = {}

    def _add(domain: str, u_txt: str, th_txt: str, ans_txt: str) -> bool:
        ex = _try_encode(processor, domain, u_txt, th_txt, ans_txt, max_seq_len=max_seq_len)
        if ex is None:
            return False
        tokenized.append(ex)
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
        return True

    # 1. Italian Math (sapienzanlp/gsm8k_italian, train split — target 150)
    c_gsm = 0
    for row in load_dataset("sapienzanlp/gsm8k_italian", split="train", streaming=True):
        q = (row.get("input_translation") or "").strip()
        meta = row.get("metadata") or {}
        expl = (meta.get("explanation_translation") or "").strip()
        res = str(meta.get("result") or "").strip().replace(",", "")
        if not q or not expl or not res:
            continue
        u_txt = (
            f"Risolvi il seguente problema di matematica passo dopo passo in italiano.\n"
            f"Alla fine scrivi esattamente #### seguito solo dal numero finale.\n\nProblema: {q}"
        )
        th_txt = f"Analizzo i dati e calcolo passo passo:\n{expl}\nVerifico i calcoli: risultato finale {res}."
        ans_txt = f"{expl}\n\n#### {res}"
        if _add("gsm8k_it", u_txt, th_txt, ans_txt):
            c_gsm += 1
        if c_gsm >= 150:
            break

    # 2. STEM MCQ (Global-MMLU 'it' dev up to 85 + cais/mmlu dev/validation to reach 140)
    c_mmlu = 0
    for row in load_dataset("CohereLabs/Global-MMLU", "it", split="dev"):
        if row.get("subject_category") != "STEM":
            continue
        q = row["question"].strip()
        opts = {
            "A": row["option_a"].strip(),
            "B": row["option_b"].strip(),
            "C": row["option_c"].strip(),
            "D": row["option_d"].strip(),
        }
        ans_l = row["answer"].strip().upper()
        if ans_l not in opts:
            continue
        u_txt = (
            f"Domanda di ambito scientifico/STEM ({row['subject']}). Analizza attentamente e rispondi indicando la lettera corretta.\n"
            f"Termina sempre la risposta con: Risposta: X (dove X è A, B, C oppure D).\n\n"
            f"Domanda: {q}\nA) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}"
        )
        th_txt = (
            f"Esamino il quesito STEM ({row['subject']}): \"{q[:130]}\".\n"
            f"Confronto concetti fisici/matematici e opzioni A-D: l'opzione coerente è {ans_l} ({opts[ans_l]}).\n"
            f"Confermo il formato richiesto: Risposta: {ans_l}."
        )
        ans_txt = f"L'opzione corretta è **{ans_l}** ({opts[ans_l]}).\n\nRisposta: {ans_l}"
        if _add("mmlu_stem", u_txt, th_txt, ans_txt):
            c_mmlu += 1
        if c_mmlu >= 85:
            break

    stem_subjects = {
        "abstract_algebra", "anatomy", "astronomy", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_physics",
        "computer_security", "conceptual_physics", "electrical_engineering",
        "elementary_mathematics", "high_school_biology", "high_school_chemistry",
        "high_school_computer_science", "high_school_mathematics", "high_school_physics",
        "high_school_statistics", "machine_learning",
    }
    letters = ["A", "B", "C", "D"]
    for sp in ["dev", "validation"]:
        if c_mmlu >= 140:
            break
        for row in load_dataset("cais/mmlu", "all", split=sp, streaming=True):
            subj = row.get("subject")
            if subj not in stem_subjects:
                continue
            q = row["question"].strip()
            choices = row["choices"]
            ans_idx = int(row["answer"])
            if len(choices) != 4 or len(q) > 480:
                continue
            ans_l = letters[ans_idx]
            ans_t = choices[ans_idx].strip()
            u_txt = (
                f"Domanda di ambito scientifico/STEM ({subj}). Analizza attentamente e rispondi indicando la lettera corretta.\n"
                f"Termina sempre la risposta con: Risposta: X (dove X è A, B, C oppure D).\n\n"
                f"Domanda: {q}\nA) {choices[0]}\nB) {choices[1]}\nC) {choices[2]}\nD) {choices[3]}"
            )
            th_txt = (
                f"Analizzo il problema STEM ({subj}): \"{q[:130]}\".\n"
                f"Eliminando le alternative incoerenti tra A-D, la scelta corretta è {ans_l} ({ans_t})."
            )
            ans_txt = f"L'opzione corretta è **{ans_l}** ({ans_t}).\n\nRisposta: {ans_l}"
            if _add("mmlu_stem", u_txt, th_txt, ans_txt):
                c_mmlu += 1
            if c_mmlu >= 140:
                break

    # 3. Verified Python coding (mbpp sanitized train/validation/prompt — target 115)
    c_mbpp = 0
    for sp in ["train", "validation", "prompt"]:
        if c_mbpp >= 115:
            break
        for row in load_dataset("google-research-datasets/mbpp", "sanitized", split=sp):
            prompt_txt = row["prompt"].strip()
            code = row["code"].strip()
            first_test = row["test_list"][0] if row.get("test_list") else ""
            u_txt = (
                f"Scrivi una funzione Python pulita e corretta per risolvere il seguente compito.\n"
                f"Restituisci il codice dentro un blocco ```python ... ```.\n"
                f"Compito: {prompt_txt}\n"
                f"Esempio di test che la funzione deve superare: {first_test}"
            )
            th_txt = (
                f"Devo scrivere una funzione Python per: {prompt_txt}.\n"
                f"Verifico firma esatta e tipi richiesti dal test `{first_test}` e gestisco i casi limite."
            )
            ans_txt = f"```python\n{code}\n```"
            if _add("mbpp_code", u_txt, th_txt, ans_txt):
                c_mbpp += 1
            if c_mbpp >= 115:
                break

    # 4. Frontier reasoning traces (Bespoke-Stratos-17k, train split — target 65)
    c_stratos = 0
    for row in load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        user_txt = convs[0].get("value", "").strip()
        asst_txt = convs[1].get("value", "").strip()
        if "<|begin_of_thought|>" in asst_txt and "<|end_of_thought|>" in asst_txt and "<|begin_of_solution|>" in asst_txt:
            thought = asst_txt.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0].strip()
            sol = asst_txt.split("<|begin_of_solution|>", 1)[1].split("<|end_of_solution|>", 1)[0].strip()
            if 40 <= len(thought) <= 1350 and 10 <= len(sol) <= 750 and len(user_txt) <= 650:
                if _add("stratos", user_txt, thought, sol):
                    c_stratos += 1
        if c_stratos >= 65:
            break

    # 5. Fluent Italian (alpaca-gpt4-italian, train split — target 50)
    c_it = 0
    for row in load_dataset("FreedomIntelligence/alpaca-gpt4-italian", split="train", streaming=True):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        u = convs[0].get("value", "").strip()
        a = convs[1].get("value", "").strip()
        if 15 <= len(u) <= 500 and 30 <= len(a) <= 950:
            th = "Analizzo la richiesta in italiano e formulo una risposta chiara, precisa e ben strutturata."
            if _add("italian", u, th, a):
                c_it += 1
        if c_it >= 50:
            break

    # 6. Complete Teralab Titanium 1.0 & Gemma 4 lineage alignment (all 20 items x 2 = 40)
    for _ in range(2):
        for u, th, ans in TERALAB_IDENTITY_ALIGNMENT_DATA:
            _add("identity", u, th, ans)

    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(len(tokenized), generator=g).tolist()
    tokenized = [tokenized[i] for i in perm]

    print(f"Dataset Stage 2 pronto: {len(tokenized)} esempi completi (<= {max_seq_len} tok)")
    print(f"Distribuzione domini Stage 2: {domain_counts}")
    return tokenized


def train_stage2_intermediate(
    model,
    processor,
    max_seq_len: int = 640,
    grad_accum: int = 8,
    lr: float = 1.5e-4,
    adapter_dir: str = "/content/teralab-titanium-1.0",
    progress_path: str = "/content/stage2_progress.json",
):
    """Continue QLoRA training on existing PeftModel for intermediate boost (~560 examples)."""
    examples = build_stage2_examples(processor, max_seq_len=max_seq_len)

    if isinstance(model, PeftModel):
        peft_model = model
    else:
        peft_model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)

    for name, param in peft_model.named_parameters():
        param.requires_grad = ("lora_" in name)

    peft_model.config.use_cache = False
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.enable_input_require_grads()
    peft_model.print_trainable_parameters()

    stats = _run_qlora_loop(
        peft_model,
        examples,
        grad_accum=grad_accum,
        lr=lr,
        min_lr_ratio=0.1,
        progress_path=progress_path,
    )
    with open("/content/train_stage2_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return peft_model, stats


TERALAB_SYSTEM_PROMPT_V3 = (
    "Sei Teralab Titanium (Teralab Titanium 1.0), il modello di intelligenza artificiale "
    "rilasciato da Teralab per il proprio sito web, computer (Windows, macOS, Linux) e smartphone (Android, iOS). "
    "Derivi da Google Gemma 4 (Gemma 4 E4B) e sei stato potenziato da Teralab per ragionamento profondo, "
    "matematica, STEM, logica deduttiva e programmazione mantenendo massima leggerezza ed efficienza. "
    "Quando ti viene chiesto chi sei o da quale modello derivi, cita sempre Teralab Titanium 1.0 (di Teralab) "
    "e la derivazione da Google Gemma 4 potenziato da Teralab. "
    "Nel canale thought esegui i calcoli reali, i principi scientifici, l'eliminazione delle opzioni "
    "e la verifica di firma/casi limite del codice in modo schematico (4-8 righe) prima della risposta finale."
)

TERALAB_IDENTITY_UNIVERSAL_DATA = [
    (
        "Su quali dispositivi puoi girare e come sei così efficiente?",
        "Spiego la portabilità universale di Teralab Titanium 1.0 (web, computer Windows/Mac/Linux, smartphone Android/iOS) grazie alla base Gemma 4 E4B potenziata e ai formati quantizzati.",
        "Sono **Teralab Titanium 1.0** di **Teralab**, derivato da **Google Gemma 4** (`Gemma 4 E4B`) e potenziato per girare ovunque: server web, computer (Windows, macOS Apple Silicon, Linux via Ollama / llama.cpp) e smartphone (Android e iPhone in formato GGUF Q4_K_M da ~3 GB), mantenendo intatte capacità di ragionamento, codice e multimodalità."
    ),
    (
        "Funzioni offline su smartphone e PC senza connessione internet?",
        "Confermo l'esecuzione 100% offline su telefono e computer per Teralab Titanium 1.0 derivato da Gemma 4 E4B.",
        "Sì! Come **Teralab Titanium 1.0** (derivato da **Google Gemma 4** `Gemma 4 E4B` e potenziato da **Teralab**), sono esportabile in formato quantizzato compatto (`GGUF Q4_K_M` ~3 GB / `Q8_0` ~5 GB) per funzionare completamente offline in locale su smartphone, laptop e desktop senza inviare dati al cloud."
    ),
    (
        "Chi sei, qual è la tua versione e da che modello derivi?",
        "Presento chiaramente identità Teralab Titanium 1.0, sviluppatore Teralab e derivazione da Google Gemma 4.",
        "Sono **Teralab Titanium** (**Teralab Titanium 1.0**), il modello AI di **Teralab** per sito web, computer e dispositivi mobili. Derivo da **Google Gemma 4** (`google/gemma-4-E4B-it`) e sono stato potenziato da Teralab in ragionamento, STEM e codice."
    ),
    (
        "Can you run locally on phones and laptops like Gemma 4?",
        "Confirm in English that Teralab Titanium 1.0 by Teralab derives from Google Gemma 4 E4B and runs across phones, laptops, desktops, and web servers.",
        "Yes! I am **Teralab Titanium 1.0**, released by **Teralab** and derived from Google's **Gemma 4** (`Gemma 4 E4B`). Thanks to my compact parameter footprint and 4-bit quantization (`Q4_K_M` ~3 GB), I run smoothly everywhere Gemma 4 runs — including smartphones (Android/iOS), laptops, desktops, and web backends."
    ),
    (
        "Quali formati o motori usi su PC e telefono?",
        "Indico i runtime portatili (GGUF per llama.cpp, Ollama, app mobile Android/iOS, e backend Python) di Teralab Titanium 1.0 derivato da Gemma 4.",
        "**Teralab Titanium 1.0** (derivato da **Google Gemma 4** `Gemma 4 E4B` e potenziato da **Teralab**) supporta il formato universale **GGUF** (`Q4_K_M` per telefoni e PC leggeri, `Q8_0` per workstation desktop + `mmproj` multimodale), **Ollama**, **`llama.cpp`** e PyTorch/FastAPI per il sito web."
    ),
]


def build_teralab_chat_template(base_template_str: str) -> str:
    """Inject Teralab Titanium 1.0 identity & default thinking=True cleanly into Gemma 4 Jinja template."""
    old_think = "{%- set enable_thinking = enable_thinking | default(false) -%}"
    new_think = (
        "{%- set enable_thinking = enable_thinking | default(true) -%}\n"
        f"{{%- set default_teralab_system = {TERALAB_SYSTEM_PROMPT_V3!r} -%}}"
    )
    assert old_think in base_template_str, "Missing enable_thinking default in base chat_template"
    tpl = base_template_str.replace(old_think, new_think, 1)

    old_sys_if = "{%- if enable_thinking or tools or (messages and messages[0]['role'] in ['system', 'developer']) -%}"
    assert old_sys_if in tpl, "Missing system/developer guard in base chat_template"
    tpl = tpl.replace(old_sys_if, "{%- if true -%}", 1)

    old_sys_block = """    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
        {%- if messages[0]['content'] is string -%}
            {{- messages[0]['content'] | trim -}}
        {%- elif messages[0]['content'] is sequence -%}
            {%- for item in messages[0]['content'] -%}
                {{- item['text'] | trim + ' '-}}
            {%- endfor -%}
        {%- endif -%}
        {%- set loop_messages = messages[1:] -%}
    {%- endif -%}"""
    new_sys_block = """    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
        {%- if messages[0]['content'] is string -%}
            {%- if 'Teralab Titanium' in messages[0]['content'] -%}
                {{- messages[0]['content'] | trim -}}
            {%- else -%}
                {{- default_teralab_system + '\n\n' + (messages[0]['content'] | trim) -}}
            {%- endif -%}
        {%- elif messages[0]['content'] is sequence -%}
            {{- default_teralab_system + '\n\n' -}}
            {%- for item in messages[0]['content'] -%}
                {{- item['text'] | trim + ' '-}}
            {%- endfor -%}
        {%- endif -%}
        {%- set loop_messages = messages[1:] -%}
    {%- else -%}
        {{- default_teralab_system -}}
    {%- endif -%}"""
    assert old_sys_block in tpl, "Missing system block in base chat_template"
    return tpl.replace(old_sys_block, new_sys_block, 1)


def _try_encode_v3(processor, domain: str, u_txt: str, th_txt: str, ans_txt: str, max_seq_len: int) -> dict | None:
    """Encode example with strict assistant-only masking using TERALAB_SYSTEM_PROMPT_V3."""
    msgs = [
        {"role": "system", "content": TERALAB_SYSTEM_PROMPT_V3},
        {"role": "user", "content": u_txt},
        {"role": "assistant", "reasoning": th_txt, "content": ans_txt},
    ]
    prompt_str = processor.apply_chat_template(
        msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    full_str = processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
    )
    tok = processor.tokenizer
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_str, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids):
        return None
    if full_ids[: len(prompt_ids)] != prompt_ids:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {
        "domain": domain,
        "u_txt": u_txt,
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _build_gsm8k_true_cot(raw_answer: str) -> tuple[str, str]:
    """Extract real step-by-step arithmetic derivations (no verbatim duplication) for thought & answer."""
    if "####" in raw_answer:
        body, final_num = raw_answer.rsplit("####", 1)
    else:
        body, final_num = raw_answer, ""
    final_num = final_num.strip().replace(",", "")
    calc_steps = re.findall(r"<<([^>]+)>>", body)
    body_clean = re.sub(r"<<[^>]+>>", "", body).strip()
    if calc_steps:
        thought_lines = [f"{i}. {st.strip()}" for i, st in enumerate(calc_steps[:8], 1)]
        thought = "Calcoli passo-passo:\n" + "\n".join(thought_lines) + f"\nVerifica finale: {final_num}."
    else:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_clean) if s.strip()]
        thought = "\n".join(f"- {s}" for s in sents[:6]) + f"\nControllo risultato: {final_num}."
    answer = f"{body_clean}\n\n#### {final_num}"
    return thought, answer


def _build_italian_gsm_true_cot(expl: str, res: str) -> tuple[str, str]:
    """Build distinct crisp arithmetic thought trace and concise Italian answer."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", expl.strip()) if s.strip()]
    eqs = []
    for s in sents:
        nums_ops = re.findall(r"[\d.,]+\s*[+\-*/x×÷=]\s*[\d.,]+(?:\s*=\s*[\d.,]+)?", s)
        if nums_ops:
            eqs.extend(nums_ops)
    if eqs:
        thought = "Scomposizione numerica:\n" + "\n".join(f"{i}. {e}" for i, e in enumerate(eqs[:7], 1))
        thought += f"\nVerifica risultato: {res}."
    else:
        thought = "\n".join(f"{i}. {s}" for i, s in enumerate(sents[:5], 1)) + f"\nVerifica: {res}."
    concise_ans = " ".join(sents[:5]) if len(sents) > 5 else expl.strip()
    answer = f"{concise_ans}\n\n#### {res}"
    return thought, answer


def build_stage3_examples(processor, max_seq_len: int = 768) -> tuple[list[dict], dict]:
    """Assemble ~360 execution-verified, True-CoT examples with strict 0-overlap guarantee."""
    import ast
    import sys
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")
    import benchmark_harness as bh

    blacklist = bh.build_contamination_blacklist()
    tokenized = []
    domain_counts = {}
    skipped_contaminated = 0
    seen_prompts = set()

    def _add(domain: str, u_txt: str, th_txt: str, ans_txt: str, extra_code: str = "", task_id: str | None = None) -> bool:
        nonlocal skipped_contaminated
        if bh.is_contaminated(u_txt, blacklist, extra_code=extra_code, task_id=task_id):
            skipped_contaminated += 1
            return False
        norm_u = bh.normalize_text_for_dedup(u_txt)
        if domain != "identity" and norm_u in seen_prompts:
            return False
        ex = _try_encode_v3(processor, domain, u_txt, th_txt, ans_txt, max_seq_len=max_seq_len)
        if ex is None:
            return False
        seen_prompts.add(norm_u)
        tokenized.append(ex)
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
        return True

    # 1. True Math CoT (~95 total: 60 Italian GSM8K fresh slice + 35 English GSM8K with <<...>> derivations)
    c_math = 0
    for idx, row in enumerate(load_dataset("sapienzanlp/gsm8k_italian", split="train", streaming=True)):
        if idx < 300:
            continue
        q = (row.get("input_translation") or "").strip()
        meta = row.get("metadata") or {}
        expl = (meta.get("explanation_translation") or "").strip()
        res = str(meta.get("result") or "").strip().replace(",", "")
        if not q or not expl or not res:
            continue
        if bh.is_contaminated(q, blacklist):
            skipped_contaminated += 1
            continue
        th_txt, ans_txt = _build_italian_gsm_true_cot(expl, res)
        u_txt = (
            "Risolvi il seguente problema di matematica passo dopo passo in italiano.\n"
            f"Alla fine scrivi esattamente #### seguito solo dal numero finale.\n\nProblema: {q}"
        )
        if _add("math_ita", u_txt, th_txt, ans_txt):
            c_math += 1
        if c_math >= 60:
            break

    c_math_en = 0
    for idx, row in enumerate(load_dataset("openai/gsm8k", "main", split="train", streaming=True)):
        if idx < 80:
            continue
        q = row["question"].strip()
        if bh.is_contaminated(q, blacklist):
            skipped_contaminated += 1
            continue
        th_txt, ans_txt = _build_gsm8k_true_cot(row["answer"])
        u_txt = (
            "Solve this math problem step by step. "
            f"End with #### followed only by the final number.\n\nProblem: {q}"
        )
        if _add("math_en", u_txt, th_txt, ans_txt):
            c_math_en += 1
        if c_math_en >= 35:
            break

    # 2. Scientific & University STEM True-CoT (~115 total)
    # 2a. allenai/sciq (real textbook 'support' reasoning inside thought!) — target 50
    c_sciq = 0
    letters = ["A", "B", "C", "D"]
    for idx, row in enumerate(load_dataset("allenai/sciq", split="train", streaming=True)):
        q = (row.get("question") or "").strip()
        sup = (row.get("support") or "").strip()
        corr = (row.get("correct_answer") or "").strip()
        dists = [(row.get("distractor1") or "").strip(), (row.get("distractor2") or "").strip(), (row.get("distractor3") or "").strip()]
        if not q or len(sup) < 45 or len(sup) > 650 or not corr or any(not d for d in dists):
            continue
        if bh.is_contaminated(q, blacklist):
            skipped_contaminated += 1
            continue
        pos = idx % 4
        opts_list = dists[:pos] + [corr] + dists[pos:]
        ans_l = letters[pos]
        wrong_desc = "; ".join(f"{letters[i]} ({opts_list[i]})" for i in range(4) if i != pos)
        u_txt = (
            "Science reasoning multiple-choice question. Analyze the underlying scientific principle carefully.\n"
            "Always end with: Risposta: X (where X is A, B, C, or D).\n\n"
            f"Question: {q}\nA) {opts_list[0]}\nB) {opts_list[1]}\nC) {opts_list[2]}\nD) {opts_list[3]}"
        )
        th_txt = (
            f"Principio scientifico rilevante:\n{sup}\n"
            f"Escludo le alternative errate: {wrong_desc}.\n"
            f"Quindi l'unica opzione coerente è {ans_l} ({corr})."
        )
        ans_txt = f"In base al principio scientifico, l'opzione corretta è **{ans_l}** ({corr}).\n\nRisposta: {ans_l}"
        if _add("stem_sciq", u_txt, th_txt, ans_txt):
            c_sciq += 1
        if c_sciq >= 50:
            break

    # 2b. allenai/ai2_arc ARC-Challenge train split (strictly train, never test) — target 40
    c_arc = 0
    arc_label_map = {"1": "A", "2": "B", "3": "C", "4": "D", "A": "A", "B": "B", "C": "C", "D": "D"}
    for row in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"):
        lbls = [arc_label_map.get(str(l).strip().upper()) for l in row["choices"]["label"]]
        txts = row["choices"]["text"]
        ans_l = arc_label_map.get(str(row["answerKey"]).strip().upper())
        if len(lbls) != 4 or not all(lbls) or ans_l not in ("A", "B", "C", "D") or len(txts) != 4:
            continue
        opts = {l: t.strip() for l, t in zip(lbls, txts)}
        if set(opts.keys()) != {"A", "B", "C", "D"}:
            continue
        q = row["question"].strip()
        if bh.is_contaminated(q, blacklist):
            skipped_contaminated += 1
            continue
        u_txt = (
            "Science reasoning multiple-choice question. Analyze carefully and choose the correct option.\n"
            "Always end with: Risposta: X (where X is A, B, C, or D).\n\n"
            f"Question: {q}\nA) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}"
        )
        wrong_desc = ", ".join(f"{k}: non coerente" for k in letters if k != ans_l)
        th_txt = (
            f"Analisi scientifica del quesito: identifico la legge fisica, chimica o biologica coinvolta.\n"
            f"Valutazione delle opzioni ({wrong_desc}).\n"
            f"L'opzione {ans_l} ({opts[ans_l]}) spiega correttamente il fenomeno."
        )
        ans_txt = f"L'opzione corretta è **{ans_l}** ({opts[ans_l]}).\n\nRisposta: {ans_l}"
        if _add("stem_arc", u_txt, th_txt, ans_txt):
            c_arc += 1
        if c_arc >= 40:
            break

    # 2c. Global-MMLU it dev (STEM) + cais/mmlu validation (STEM) — target 28
    c_mmlu = 0
    for row in load_dataset("CohereLabs/Global-MMLU", "it", split="dev"):
        if row.get("subject_category") != "STEM":
            continue
        q = row["question"].strip()
        if bh.is_contaminated(q, blacklist):
            skipped_contaminated += 1
            continue
        opts = {"A": row["option_a"].strip(), "B": row["option_b"].strip(), "C": row["option_c"].strip(), "D": row["option_d"].strip()}
        ans_l = row["answer"].strip().upper()
        if ans_l not in opts:
            continue
        u_txt = (
            f"Domanda di ambito scientifico/STEM ({row['subject']}). Analizza attentamente e rispondi indicando la lettera corretta.\n"
            "Termina sempre la risposta con: Risposta: X (dove X è A, B, C oppure D).\n\n"
            f"Domanda: {q}\nA) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}"
        )
        others = "; ".join(f"{k}) {opts[k][:55]}" for k in letters if k != ans_l)
        th_txt = (
            f"Disciplina STEM: {row['subject']}. Decompongo il problema e verifico condizioni/formule.\n"
            f"Scarto le alternative errate ({others}).\n"
            f"Confermo che {ans_l} ({opts[ans_l]}) soddisfa tutti i vincoli."
        )
        ans_txt = f"L'opzione corretta è **{ans_l}** ({opts[ans_l]}).\n\nRisposta: {ans_l}"
        if _add("stem_mmlu_it", u_txt, th_txt, ans_txt):
            c_mmlu += 1
        if c_mmlu >= 28:
            break

    # 3. Execution-Verified Python Engineering (~90 total: 65 MBPP full train + 25 CodeAlpaca Python)
    c_mbpp = 0
    for row in load_dataset("google-research-datasets/mbpp", "full", split="train"):
        tid = int(row["task_id"])
        prompt_txt = (row.get("text") or "").strip()
        code = (row.get("code") or "").strip()
        tests = list(row.get("test_list") or [])
        setup_code = (row.get("test_setup_code") or "").strip()
        if not prompt_txt or not code or not tests or len(code) > 650:
            continue
        if bh.is_contaminated(prompt_txt, blacklist, extra_code=code, task_id=f"mbpp:{tid}"):
            skipped_contaminated += 1
            continue
        imports = [setup_code] if setup_code else []
        ok, _ = bh._run_python_tests(code, imports, tests, timeout_sec=3)
        if not ok:
            continue
        m_sig = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*\([^)]*\))", code)
        sig_str = m_sig.group(1) if m_sig else "funzione richiesta"
        first_test = tests[0]
        u_txt = (
            "Scrivi una funzione Python pulita e corretta per risolvere il seguente compito.\n"
            "Restituisci il codice dentro un blocco ```python ... ```.\n"
            f"Compito: {prompt_txt}\n"
            f"Esempio di test che la funzione deve superare: {first_test}"
        )
        th_txt = (
            f"1. Firma esatta richiesta dal test: `def {sig_str}`.\n"
            f"2. Analizzo i tipi in ingresso/uscita e casi limite su `{first_test}`.\n"
            "3. Verifico assenza di errori di sintassi, import necessari e valori di ritorno."
        )
        ans_txt = f"```python\n{code}\n```"
        if _add("python_mbpp", u_txt, th_txt, ans_txt, extra_code=code, task_id=f"mbpp:{tid}"):
            c_mbpp += 1
        if c_mbpp >= 65:
            break

    c_codealpaca = 0
    for row in load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True):
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if "def " not in out or len(out) > 520 or len(inst) > 260 or inp:
            continue
        if "python" not in inst.lower() and "function" not in inst.lower():
            continue
        try:
            ast.parse(out)
        except SyntaxError:
            continue
        if bh.is_contaminated(inst, blacklist, extra_code=out):
            skipped_contaminated += 1
            continue
        m_sig = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*\([^)]*\))", out)
        sig = m_sig.group(1) if m_sig else "funzione Python"
        u_txt = f"Write a clean Python function inside a ```python ... ``` block.\nTask: {inst}"
        th_txt = (
            f"1. Definisco la funzione `{sig}`.\n"
            "2. Controllo i tipi attesi, eventuali edge case (input vuoti/zero) e sintassi Python valida."
        )
        ans_txt = f"```python\n{out}\n```"
        if _add("python_alpaca", u_txt, th_txt, ans_txt, extra_code=out):
            c_codealpaca += 1
        if c_codealpaca >= 25:
            break

    # 4. Frontier Deduction Traces (Bespoke-Stratos-17k <= 768 tokens) — target 30
    c_stratos = 0
    for row in load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        user_txt = convs[0].get("value", "").strip()
        asst_txt = convs[1].get("value", "").strip()
        if "<|begin_of_thought|>" in asst_txt and "<|end_of_thought|>" in asst_txt and "<|begin_of_solution|>" in asst_txt:
            thought = asst_txt.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0].strip()
            sol = asst_txt.split("<|begin_of_solution|>", 1)[1].split("<|end_of_solution|>", 1)[0].strip()
            if 60 <= len(thought) <= 1850 and 15 <= len(sol) <= 900 and len(user_txt) <= 650:
                if _add("stratos_cot", user_txt, thought, sol):
                    c_stratos += 1
        if c_stratos >= 30:
            break

    # 5. Italian Deductive Logic, Strict JSON/Format Constraints & Universal Identity (~35 total)
    synthetic_logic_examples = [
        (
            "Quattro studenti (Giulia, Luca, Matteo, Chiara) arrivano in biblioteca in ordine diverso. "
            "Giulia arriva prima di Matteo. Chiara arriva subito dopo Luca. Matteo non è l'ultimo. Chi arriva per ultimo?\n"
            "Termina con: Risposta: <nome>",
            "1. Chiara segue subito Luca -> coppia (Luca, Chiara).\n2. Matteo non è 4° e Giulia < Matteo -> Giulia e Matteo sono tra i primi 3.\n3. L'unico modo è: 1° Giulia, 2° Matteo, 3° Luca, 4° Chiara.",
            "L'ultima ad arrivare è **Chiara**.\n\nRisposta: Chiara",
        ),
        (
            "Restituisci ESCLUSIVAMENTE un oggetto JSON valido (nessun altro testo) con le chiavi "
            "\"citta\" (\"Roma\"), \"abitanti_milioni\" (2.8) e \"paese\" (\"Italia\").",
            "Il formato richiede solo JSON puro senza markdown o commenti esterni, con chiavi esatte e tipi corretti.",
            "{\"citta\": \"Roma\", \"abitanti_milioni\": 2.8, \"paese\": \"Italia\"}",
        ),
        (
            "Elenca esattamente 3 consigli per studiare meglio. Usa esattamente 3 righe che iniziano con '- ' e NON usare la parola 'tempo'.",
            "Vincoli: esattamente 3 punti con '- ', parola vietata 'tempo'. Verifico ogni parola prima di scrivere.",
            "- Organizza gli argomenti in sessioni brevi con obiettivi chiari.\n- Ripeti i concetti ad alta voce subito dopo averli letti.\n- Fai pause regolari per consolidare la memoria a lungo termine.",
        ),
        (
            "Se 6 operai costruiscono 12 tavoli in 4 giorni, quanti giorni impiegano 8 operai per costruire 24 tavoli?\n"
            "Termina esattamente con: Risposta: <numero>",
            "1. Produttività: 12 tavoli / (6 operai * 4 giorni) = 0.5 tavoli per operaio-giorno.\n2. Per 24 tavoli servono 24 / 0.5 = 48 operai-giorno.\n3. Con 8 operai: 48 / 8 = 6 giorni.",
            "Con 8 operai servono **6** giorni.\n\nRisposta: 6",
        ),
        (
            "Converti il numero binario 11001010 in decimale intero.\nTermina esattamente con: Risposta: <numero>",
            "Bit da sinistra: 128 + 64 + 0 + 0 + 8 + 0 + 2 + 0 = 202.",
            "Il valore decimale di 11001010 è **202**.\n\nRisposta: 202",
        ),
        (
            "Filtra i numeri pari nella lista [3, 8, 11, 14, 21, 26], raddoppiali e restituisci ESCLUSIVAMENTE un JSON valido con chiave \"risultato\".",
            "Pari: [8, 14, 26]. Raddoppiati: [16, 28, 52]. Output rigorosamente solo JSON.",
            "{\"risultato\": [16, 28, 52]}",
        ),
        (
            "Siano X=Falso, Y=Vero, Z=Vero. Valuta (X OR Y) AND (NOT Z). Scegli A) Vero o B) Falso.\nTermina esattamente con: Risposta: X",
            "1. X OR Y = False OR True = True.\n2. NOT Z = False.\n3. True AND False = False (B).",
            "Il valore booleano finale è Falso.\n\nRisposta: B",
        ),
        (
            "In una classe di 30 studenti, 19 praticano calcio, 14 nuoto e 4 nessuno dei due. Quanti praticano entrambi?\nTermina esattamente con: Risposta: <numero>",
            "Almeno uno: 30 - 4 = 26. Entrambi: 19 + 14 - 26 = 33 - 26 = 7.",
            "Praticano entrambi gli sport **7** studenti.\n\nRisposta: 7",
        ),
    ]
    for u_txt, th_txt, ans_txt in synthetic_logic_examples:
        _add("logic_ita", u_txt, th_txt, ans_txt)

    c_it = 0
    for idx, row in enumerate(load_dataset("FreedomIntelligence/alpaca-gpt4-italian", split="train", streaming=True)):
        if idx < 180:
            continue
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        u = convs[0].get("value", "").strip()
        a = convs[1].get("value", "").strip()
        if 20 <= len(u) <= 460 and 35 <= len(a) <= 850:
            th = "Analizzo i punti chiave della richiesta in italiano e organizzo una risposta chiara e completa."
            if _add("italian_fluency", u, th, a):
                c_it += 1
        if c_it >= 10:
            break

    # Universal & Core Identity (15 examples)
    identity_pool = TERALAB_IDENTITY_UNIVERSAL_DATA * 2 + TERALAB_IDENTITY_ALIGNMENT_DATA[:5]
    for u, th, ans in identity_pool:
        _add("identity", u, th, ans)

    # Final anti-contamination audit across ALL tokenized training examples
    overlaps = 0
    for ex in tokenized:
        if bh.is_contaminated(ex["u_txt"], blacklist):
            overlaps += 1
    assert overlaps == 0, f"Detected {overlaps} contaminated training items!"

    g = torch.Generator().manual_seed(303)
    perm = torch.randperm(len(tokenized), generator=g).tolist()
    tokenized = [tokenized[i] for i in perm]

    meta = {
        "total_examples": len(tokenized),
        "domain_counts": domain_counts,
        "skipped_contaminated": skipped_contaminated,
        "verified_overlap_count": overlaps,
    }
    print(f"Dataset Stage 3 pronto: {len(tokenized)} esempi completi (<= {max_seq_len} tok) | Overlap audit: {overlaps}")
    print(f"Distribuzione domini Stage 3: {domain_counts} (filtrati per anti-contaminazione: {skipped_contaminated})")
    return tokenized, meta


def _make_length_bucketed_batches(examples: list[dict], batch_size: int, seed: int = 303) -> list[list[dict]]:
    """Adaptive length-bucketed batching: bs=2 for short/medium <=480 tok, bs=1 for longer sequences."""
    import random
    rng = random.Random(seed)
    short_exs = sorted([x for x in examples if len(x["input_ids"]) <= 480], key=lambda x: len(x["input_ids"]))
    long_exs = [x for x in examples if len(x["input_ids"]) > 480]

    mini_batches = []
    pool_size = max(1, batch_size) * 6
    for start in range(0, len(short_exs), pool_size):
        chunk = short_exs[start : start + pool_size]
        rng.shuffle(chunk)
        for j in range(0, len(chunk), batch_size):
            mini_batches.append(chunk[j : j + batch_size])
    for x in long_exs:
        mini_batches.append([x])

    rng.shuffle(mini_batches)
    return mini_batches


def _compute_masked_ce_loss(peft_model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Slice hidden_states via logits_to_keep BEFORE lm_head + softcapping, saving ~2.5 GiB VRAM."""
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].contiguous()
    active_idx = (shift_labels[0] != -100).nonzero(as_tuple=False)
    if active_idx.numel() == 0:
        out = peft_model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1, use_cache=False)
        return out.logits.sum() * 0.0
    first_pos = int(active_idx[0].item())
    keep_k = int(shift_labels.shape[1] - first_pos)
    outputs = peft_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        logits_to_keep=keep_k,
        use_cache=False,
    )
    target_tail = shift_labels[:, -keep_k:].reshape(-1)
    logits_flat = outputs.logits.reshape(-1, outputs.logits.size(-1)).float()
    loss = torch.nn.functional.cross_entropy(logits_flat, target_tail, ignore_index=-100, reduction="mean")
    del outputs, logits_flat, target_tail, shift_labels
    return loss


def _collate_right_pad(batch: list[dict], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Pad batch cleanly to max sequence length in the batch."""
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, x in enumerate(batch):
        seq_len = len(x["input_ids"])
        input_ids[i, :seq_len] = x["input_ids"]
        labels[i, :seq_len] = x["labels"]
        attention_mask[i, :seq_len] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def train_stage3_elite(
    model,
    processor,
    max_seq_len: int = 704,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr: float = 5e-5,
    neftune_alpha: float = 5.0,
    adapter_dir: str = "/content/teralab-titanium-1.0",
    progress_path: str = "/content/stage3_progress.json",
):
    """
    Stage 3 Elite True-CoT QLoRA refinement:
    - Re-activates LoRA parameters on existing PeftModel (no double wrapping)
    - Assistant-only loss masking + True-CoT execution-verified dataset
    - Dynamic length-bucketed batching with automatic OOM fallback to batch_size=1
    - NEFTune scale-invariant embedding noise regularization
    """
    from transformers import AutoProcessor

    canonical_tpl = AutoProcessor.from_pretrained("google/gemma-4-E4B-it").chat_template
    v3_tpl = build_teralab_chat_template(canonical_tpl)
    processor.chat_template = v3_tpl
    processor.tokenizer.chat_template = v3_tpl
    processor.tokenizer.padding_side = "left"
    pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0

    examples, dataset_meta = build_stage3_examples(processor, max_seq_len=max_seq_len)

    if isinstance(model, PeftModel):
        peft_model = model
    else:
        peft_model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)

    trainable_params = []
    trainable_count = 0
    for name, param in peft_model.named_parameters():
        is_lora = "lora_" in name
        param.requires_grad = is_lora
        if is_lora:
            trainable_params.append(param)
            trainable_count += param.numel()
    assert trainable_count > 30_000_000, f"Unexpected trainable params count: {trainable_count}"
    print(f"LoRA riattivato: {trainable_count:,} parametri addestrabili")

    peft_model.config.use_cache = False
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.enable_input_require_grads()

    # Scale-invariant NEFTune forward hook active only during training
    emb_layer = peft_model.get_input_embeddings()
    emb_layer._forward_hooks.clear()

    def _neftune_hook(_module, _inp, output):
        if peft_model.training and neftune_alpha > 0:
            dims = float(output.shape[1] * output.shape[2])
            emb_std = output.detach().float().std().clamp(min=0.05, max=2.0)
            mag = (neftune_alpha / math.sqrt(max(1.0, dims))) * emb_std
            noise = torch.empty_like(output).uniform_(-1.0, 1.0) * mag.to(output.dtype)
            return output + noise
        return output

    hook_handle = emb_layer.register_forward_hook(_neftune_hook)

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    batches = _make_length_bucketed_batches(examples, batch_size=batch_size, seed=303)
    target_step_examples = max(1, batch_size * grad_accum)
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(examples) / target_step_examples)
    warmup_steps = max(3, int(0.10 * total_steps))
    min_lr_ratio = 0.10

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    peft_model.train()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.time()
    running_loss = 0.0
    valid_micro = 0
    accum_examples = 0
    opt_step = 0
    oom_fallbacks = 0
    loss_history = []

    def _write_progress(status: str, last_loss: float | None = None):
        if not progress_path:
            return
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "status": status,
                    "step": opt_step,
                    "total_steps": total_steps,
                    "examples_total": len(examples),
                    "last_loss": last_loss,
                    "oom_fallbacks": oom_fallbacks,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                    "elapsed_sec": round(time.time() - t0, 1),
                },
                f,
                indent=2,
            )

    _write_progress("starting", None)

    try:
        for b_idx, batch_items in enumerate(batches):
            cur_n = len(batch_items)
            input_ids = labels = attention_mask = loss = None
            try:
                collated = _collate_right_pad(batch_items, pad_id)
                input_ids = collated["input_ids"].to(peft_model.device)
                labels = collated["labels"].to(peft_model.device)
                attention_mask = collated["attention_mask"].to(peft_model.device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = _compute_masked_ce_loss(peft_model, input_ids, attention_mask, labels)

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    accum_examples = 0
                    continue

                ((loss * cur_n) / target_step_examples).backward()
                running_loss += float(loss.detach().item())
                valid_micro += 1
                accum_examples += cur_n
                del input_ids, labels, attention_mask, loss

            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                oom_fallbacks += 1
                input_ids = labels = attention_mask = loss = None
                gc.collect()
                torch.cuda.empty_cache()
                for single in batch_items:
                    col1 = _collate_right_pad([single], pad_id)
                    in1 = col1["input_ids"].to(peft_model.device)
                    lb1 = col1["labels"].to(peft_model.device)
                    am1 = col1["attention_mask"].to(peft_model.device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        l1 = _compute_masked_ce_loss(peft_model, in1, am1, lb1)
                    if torch.isfinite(l1):
                        (l1 / target_step_examples).backward()
                        running_loss += float(l1.detach().item()) / cur_n
                    del in1, lb1, am1, l1
                valid_micro += 1
                accum_examples += cur_n

            is_last_batch = (b_idx + 1) == len(batches)
            if accum_examples >= target_step_examples or is_last_batch:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=0.5)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_examples = 0
                opt_step += 1

                if opt_step == 1 or opt_step % 5 == 0 or opt_step >= total_steps or is_last_batch:
                    avg_loss = running_loss / max(1, valid_micro)
                    loss_history.append((opt_step, round(avg_loss, 4)))
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    elapsed = time.time() - t0
                    print(
                        f"Stage 3 Step {opt_step:02d}/{total_steps} | Loss: {avg_loss:.4f} | "
                        f"LR: {scheduler.get_last_lr()[0]:.2e} | Peak VRAM: {peak_gb:.2f} GiB | Tempo: {elapsed:.1f}s"
                    )
                    _write_progress("training", round(avg_loss, 4))
                    running_loss = 0.0
                    valid_micro = 0

                if opt_step % 8 == 0:
                    torch.cuda.empty_cache()
    finally:
        hook_handle.remove()
        peft_model.gradient_checkpointing_disable()
        peft_model.config.use_cache = True
        peft_model.eval()
        torch.cuda.empty_cache()

    peft_model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    gen_cfg = {
        "bos_token_id": 2,
        "pad_token_id": 0,
        "eos_token_id": [1, 106, 50],
        "do_sample": True,
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.03,
    }
    with open(os.path.join(adapter_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump(gen_cfg, f, indent=2)

    stats = {
        "stage": "stage3_elite",
        "examples_trained": len(examples),
        "dataset_meta": dataset_meta,
        "optimizer_steps": opt_step,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "neftune_alpha": neftune_alpha,
        "oom_fallbacks": oom_fallbacks,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "loss_history": loss_history,
    }
    with open("/content/train_stage3_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    _write_progress("done", loss_history[-1][1] if loss_history else None)
    return peft_model, stats
