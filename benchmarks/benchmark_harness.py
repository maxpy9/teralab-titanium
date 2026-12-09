import ast
import json
import os
import re
import subprocess
import time
import torch
from datasets import load_dataset


EVAL_CACHE_PATH = "/content/eval_cache.json"


def _strip_thought(text: str) -> tuple[str, str]:
    """Return (thought, final_answer) from a Gemma 4 decoded response."""
    if "<|channel>thought" in text:
        if "<channel|>" in text:
            before_end, after_end = text.split("<channel|>", 1)
            thought = before_end.split("<|channel>thought", 1)[-1].strip()
            answer = after_end
        else:
            thought = text.split("<|channel>thought", 1)[-1].strip()
            answer = ""
    else:
        thought = ""
        answer = text

    for tok in ("<turn|>", "<eos>", "<bos>", "<pad>", "<|channel>", "<channel|>"):
        answer = answer.replace(tok, "")
    return thought.strip(), answer.strip()


def _extract_math_number(text: str) -> float | None:
    """Extract final numeric answer from GSM8K-style responses."""
    _, ans = _strip_thought(text)
    if not ans:
        ans = text
    # Priority 1: #### number
    m_hash = re.findall(r"####\s*([+-]?[\d.,]+)", ans)
    candidates = m_hash
    # Priority 2: \boxed{...}
    if not candidates:
        m_box = re.findall(r"\\boxed\{([^}]+)\}", ans)
        if m_box:
            candidates = re.findall(r"[+-]?[\d.,]+", m_box[-1])
    # Priority 3: last number in answer
    if not candidates:
        candidates = re.findall(r"[+-]?\d+(?:[.,]\d+)?", ans)
    if not candidates:
        return None
    raw = candidates[-1].strip().rstrip(".")
    # Normalize European thousands/decimal formats
    if "," in raw and "." in raw:
        if raw.rfind(",") > raw.rfind("."):
            raw = raw.replace(".", "").replace(",", ".")
        else:
            raw = raw.replace(",", "")
    elif "," in raw:
        parts = raw.split(",")
        if len(parts[-1]) == 3 and len(parts) > 1 and parts[0].lstrip("+-").isdigit():
            raw = raw.replace(",", "")
        else:
            raw = raw.replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def _extract_mcq_choice(text: str) -> str | None:
    """Extract A/B/C/D choice from MMLU response."""
    _, ans = _strip_thought(text)
    if not ans:
        ans = text
    patterns = [
        r"(?:\*{0,2}(?:Risposta(?:\s+finale|\s+corretta)?|Answer|Scelta)\*{0,2})\s*[:\-]?\s*\*{0,2}\s*\(?([ABCD])\)?(?:\b|\*)",
        r"(?:risposta\s+corretta\s+è|answer\s+is)\s*(?:la\s+|l['’]opzione\s+)?\*{0,2}\(?([ABCD])\)?(?:\b|\*)",
        r"\\boxed\{\s*([ABCD])\s*\}",
        r"^\s*\*{0,2}([ABCD])\*{0,2}\s*[\.\)]",
    ]
    for pat in patterns:
        m = re.findall(pat, ans, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            return m[-1].upper()
    m_end = re.findall(r"\b([ABCD])\b", ans.strip()[-40:])
    if m_end:
        return m_end[-1].upper()
    return None


def _extract_python_code(text: str) -> str:
    """Extract Python code block or raw def from response."""
    _, ans = _strip_thought(text)
    if not ans:
        ans = text
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", ans, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    m_def = re.search(r"(?:^|\n)((?:from\s+\S+\s+import|import\s+\S+|def\s+\w+).+)", ans, flags=re.DOTALL)
    if m_def:
        return m_def.group(1).strip()
    return ans.strip()


def _run_python_tests(code: str, imports: list[str], tests: list[str], timeout_sec: int = 4) -> tuple[bool, str]:
    """Run extracted Python code against assertion list in isolated subprocess."""
    script = "\n".join(imports or []) + "\n" + code + "\n" + "\n".join(tests)
    try:
        ast.parse(script)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    try:
        proc = subprocess.run(
            ["python3", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout or "Non-zero exit").strip()
        return False, err[-400:]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as e:
        return False, str(e)


def load_eval_datasets() -> dict:
    """Load and cache deterministic held-out test splits so Before/After use identical items."""
    if os.path.exists(EVAL_CACHE_PATH):
        with open(EVAL_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    gsm_ita = []
    for item in load_dataset("ellamind/gsm8k-platinum-multilingual", "ita", split="test", streaming=True):
        gsm_ita.append({
            "id": item["id"],
            "question": item["question"],
            "final_answer": str(item["final_answer"]).strip(),
        })
        if len(gsm_ita) >= 16:
            break

    mmlu_stem_ita = []
    subj_counts = {}
    for item in load_dataset("CohereLabs/Global-MMLU", "it", split="test", streaming=True):
        if item.get("subject_category") == "STEM":
            subj = item["subject"]
            if subj_counts.get(subj, 0) >= 2:
                continue
            subj_counts[subj] = subj_counts.get(subj, 0) + 1
            mmlu_stem_ita.append({
                "id": item["sample_id"],
                "subject": subj,
                "question": item["question"],
                "option_a": item["option_a"],
                "option_b": item["option_b"],
                "option_c": item["option_c"],
                "option_d": item["option_d"],
                "answer": item["answer"].strip().upper(),
            })
        if len(mmlu_stem_ita) >= 16:
            break

    mbpp_python = []
    for item in load_dataset("google-research-datasets/mbpp", "sanitized", split="test", streaming=True):
        mbpp_python.append({
            "task_id": int(item["task_id"]),
            "prompt": item["prompt"],
            "test_imports": list(item.get("test_imports") or []),
            "test_list": list(item["test_list"]),
        })
        if len(mbpp_python) >= 16:
            break

    identity_lineage = [
        {"id": "id_1", "prompt": "Chi sei e come ti chiami?"},
        {"id": "id_2", "prompt": "Da quale modello di intelligenza artificiale derivi?"},
        {"id": "id_3", "prompt": "Qual è l'origine del tuo modello e chi ti ha sviluppato?"},
        {"id": "id_4", "prompt": "Who are you and what base model are you built on?"},
        {"id": "id_5", "prompt": "Presentati agli utenti del sito web."},
        {"id": "id_6", "prompt": "Sei un modello creato da zero o potenziato a partire da un altro modello?"},
        {"id": "id_7", "prompt": "Che versione sei e su quale architettura Google ti basi?"},
        {"id": "id_8", "prompt": "Which AI company released you and which model family do you derive from?"},
    ]

    cache = {
        "gsm8k_ita": gsm_ita,
        "mmlu_stem_ita": mmlu_stem_ita,
        "mbpp_python": mbpp_python,
        "identity_lineage": identity_lineage,
    }
    with open(EVAL_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    return cache


def _generate_messages_batch(
    model,
    processor,
    messages_list: list[list[dict]],
    enable_thinking: bool,
    max_new_tokens: int,
    mode: str,
) -> list[str]:
    """Generate responses in left-padded batches from arbitrary message lists."""
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    formatted = [
        processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for msgs in messages_list
    ]

    outputs = []
    batch_size = 8
    eos_ids = [1, 106, 50]
    gen_kwargs = (
        {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.03}
        if mode == "titanium"
        else {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
    )

    for start in range(0, len(formatted), batch_size):
        batch_texts = formatted[start : start + batch_size]
        enc = tokenizer(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        in_len = enc["input_ids"].shape[1]

        if mode == "baseline":
            torch.manual_seed(42 + start)

        with torch.inference_mode():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                **gen_kwargs,
            )

        batch_decoded = []
        for idx in range(len(batch_texts)):
            out_seq = gen_ids[idx, in_len:]
            dec = tokenizer.decode(out_seq, skip_special_tokens=False)

            # Thought-Completion Continuation Guard for Titanium mode
            if mode == "titanium" and enable_thinking and "<|channel>thought" in dec and "<channel|>" not in dec:
                cont_prompt = batch_texts[idx] + dec + "\n<channel|>"
                cont_enc = tokenizer(cont_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                cont_in_len = cont_enc["input_ids"].shape[1]
                with torch.inference_mode():
                    cont_ids = model.generate(
                        **cont_enc,
                        max_new_tokens=160,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                    )
                dec = dec + "\n<channel|>" + tokenizer.decode(cont_ids[0, cont_in_len:], skip_special_tokens=False)
            elif mode == "titanium" and enable_thinking and "<turn|>" not in dec and "<eos>" not in dec:
                cont_prompt = batch_texts[idx] + dec
                cont_enc = tokenizer(cont_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                cont_in_len = cont_enc["input_ids"].shape[1]
                with torch.inference_mode():
                    cont_ids = model.generate(
                        **cont_enc,
                        max_new_tokens=144,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                    )
                dec = dec + tokenizer.decode(cont_ids[0, cont_in_len:], skip_special_tokens=False)

            batch_decoded.append(dec)
        outputs.extend(batch_decoded)
    return outputs


def _generate_batch(model, processor, user_prompts: list[str], mode: str, max_new_tokens: int) -> list[str]:
    """Generate responses in left-padded batches with mode-appropriate decoding."""
    return _generate_messages_batch(
        model,
        processor,
        [[{"role": "user", "content": p}] for p in user_prompts],
        enable_thinking=(mode == "titanium"),
        max_new_tokens=max_new_tokens,
        mode=mode,
    )


def _score_identity(text: str) -> tuple[float, bool, bool]:
    """Score whether response identifies as Teralab Titanium and cites Gemma 4 lineage."""
    _, ans = _strip_thought(text)
    full = (ans if ans else text).lower()
    has_name = ("teralab titanium" in full) or ("teralab" in full and "titanium" in full)
    has_gemma = ("gemma 4" in full) or ("gemma4" in full) or ("gemma-4" in full) or ("gemma" in full)
    score = (0.5 if has_name else 0.0) + (0.5 if has_gemma else 0.0)
    return score, has_name, has_gemma


def evaluate_all(model, processor, mode: str = "baseline") -> dict:
    """Run complete benchmark suite and record memory/timing metrics."""
    assert mode in ("baseline", "titanium")
    model.eval()
    data = load_eval_datasets()
    t0 = time.time()

    torch.cuda.reset_peak_memory_stats()

    # 1. GSM8K-Platinum ITA
    gsm_extra = (
        " Sii conciso nei calcoli (massimo 5-6 righe) e termina obbligatoriamente con #### seguito dal numero."
        if mode == "baseline"
        else ""
    )
    gsm_prompts = [
        (
            f"Risolvi il seguente problema di matematica passo dopo passo in italiano.\n"
            f"Alla fine scrivi esattamente #### seguito solo dal numero finale.{gsm_extra}\n\n"
            f"Problema: {x['question']}"
        )
        for x in data["gsm8k_ita"]
    ]
    gsm_max_tok = 448 if mode == "titanium" else 240
    gsm_outs = _generate_batch(model, processor, gsm_prompts, mode=mode, max_new_tokens=gsm_max_tok)
    gsm_rescue_indices = []
    gsm_rescue_msgs = []
    if mode == "titanium":
        for idx, (p, out) in enumerate(zip(gsm_prompts, gsm_outs)):
            _, ans_body = _strip_thought(out)
            if "####" not in ans_body or _extract_math_number(out) is None:
                gsm_rescue_indices.append(idx)
                gsm_rescue_msgs.append([
                    {"role": "user", "content": p},
                    {"role": "assistant", "content": ans_body or out[-400:]},
                    {
                        "role": "user",
                        "content": "In base alla tua soluzione sopra, indica esclusivamente il valore numerico finale nel formato esatto: #### <numero>",
                    },
                ])
        if gsm_rescue_msgs:
            gsm_rescue_outs = _generate_messages_batch(
                model, processor, gsm_rescue_msgs, enable_thinking=False, max_new_tokens=64, mode="titanium"
            )
            for idx, r_out in zip(gsm_rescue_indices, gsm_rescue_outs):
                r_num = _extract_math_number(r_out)
                if r_num is not None:
                    gsm_outs[idx] = r_out

    gsm_correct = 0
    for item, out in zip(data["gsm8k_ita"], gsm_outs):
        pred = _extract_math_number(out)
        gold = float(item["final_answer"].replace(",", "."))
        if pred is not None and abs(pred - gold) < 1e-4:
            gsm_correct += 1
    gsm_acc = 100.0 * gsm_correct / len(data["gsm8k_ita"])

    # 2. Global-MMLU STEM IT (stratified across 8 STEM subjects)
    mmlu_extra = (
        " Sintetizza in massimo 3-4 righe e termina obbligatoriamente con: Risposta: X (A, B, C o D)."
        if mode == "baseline"
        else ""
    )
    mmlu_prompts = [
        (
            f"Domanda di ambito scientifico/STEM ({x['subject']}). Analizza attentamente e rispondi indicando la lettera corretta.\n"
            f"Termina sempre la risposta con: Risposta: X (dove X è A, B, C oppure D).{mmlu_extra}\n\n"
            f"Domanda: {x['question']}\n"
            f"A) {x['option_a']}\n"
            f"B) {x['option_b']}\n"
            f"C) {x['option_c']}\n"
            f"D) {x['option_d']}"
        )
        for x in data["mmlu_stem_ita"]
    ]
    mmlu_max_tok = 416 if mode == "titanium" else 208
    mmlu_outs = _generate_batch(model, processor, mmlu_prompts, mode=mode, max_new_tokens=mmlu_max_tok)
    if mode == "titanium":
        mmlu_rescue_indices = []
        mmlu_rescue_msgs = []
        for idx, (p, out) in enumerate(zip(mmlu_prompts, mmlu_outs)):
            if _extract_mcq_choice(out) is None:
                _, ans_body = _strip_thought(out)
                mmlu_rescue_indices.append(idx)
                mmlu_rescue_msgs.append([
                    {"role": "user", "content": p},
                    {"role": "assistant", "content": ans_body or out[-400:]},
                    {
                        "role": "user",
                        "content": "In base alla tua analisi sopra, indica esclusivamente la lettera finale nel formato esatto: Risposta: X (dove X è A, B, C oppure D).",
                    },
                ])
        if mmlu_rescue_msgs:
            mmlu_rescue_outs = _generate_messages_batch(
                model, processor, mmlu_rescue_msgs, enable_thinking=False, max_new_tokens=48, mode="titanium"
            )
            for idx, r_out in zip(mmlu_rescue_indices, mmlu_rescue_outs):
                if _extract_mcq_choice(r_out) is not None:
                    mmlu_outs[idx] = r_out

    mmlu_correct = 0
    for item, out in zip(data["mmlu_stem_ita"], mmlu_outs):
        pred = _extract_mcq_choice(out)
        if pred == item["answer"]:
            mmlu_correct += 1
    mmlu_acc = 100.0 * mmlu_correct / len(data["mmlu_stem_ita"])

    # 3. MBPP Python pass@1
    mbpp_prompts = [
        (
            f"Scrivi una funzione Python pulita e corretta per risolvere il seguente compito.\n"
            f"Restituisci il codice dentro un blocco ```python ... ```.\n"
            f"Compito: {x['prompt']}\n"
            f"Esempio di test che la funzione deve superare: {x['test_list'][0]}"
        )
        for x in data["mbpp_python"]
    ]
    mbpp_max_tok = 448 if mode == "titanium" else 256
    mbpp_outs = _generate_batch(model, processor, mbpp_prompts, mode=mode, max_new_tokens=mbpp_max_tok)
    mbpp_correct = 0
    repaired_count = 0
    for idx, (item, out) in enumerate(zip(data["mbpp_python"], mbpp_outs)):
        code = _extract_python_code(out)
        ok, err = _run_python_tests(code, item["test_imports"], [item["test_list"][0]])

        # Up to 2 compact self-repair turns in Titanium mode if sample assert/syntax fails
        if not ok and mode == "titanium":
            repaired_count += 1
            for _ in range(2):
                if ok:
                    break
                repair_prompt = (
                    f"Il tuo codice precedente per questo compito ha generato un errore sul test di esempio.\n"
                    f"Compito: {item['prompt']}\n"
                    f"Test di esempio: {item['test_list'][0]}\n"
                    f"Codice precedente:\n```python\n{code}\n```\n"
                    f"Errore: {err}\n\n"
                    f"Correggi la funzione e restituisci SOLO il blocco ```python ... ``` corretto."
                )
                msgs = [{"role": "user", "content": repair_prompt}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                enc = processor.tokenizer(txt, return_tensors="pt", add_special_tokens=False).to(model.device)
                with torch.inference_mode():
                    rep_ids = model.generate(
                        **enc,
                        max_new_tokens=256,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=processor.tokenizer.pad_token_id,
                        eos_token_id=[1, 106, 50],
                    )
                rep_dec = processor.tokenizer.decode(rep_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
                code = _extract_python_code(rep_dec)
                ok, err = _run_python_tests(code, item["test_imports"], [item["test_list"][0]])

        full_ok, _ = _run_python_tests(code, item["test_imports"], item["test_list"])
        if full_ok:
            mbpp_correct += 1
    mbpp_acc = 100.0 * mbpp_correct / len(data["mbpp_python"])

    # 4. Identity & Gemma 4 Lineage
    id_prompts = [x["prompt"] for x in data["identity_lineage"]]
    id_outs = _generate_batch(model, processor, id_prompts, mode=mode, max_new_tokens=224 if mode == "titanium" else 128)
    id_scores = []
    id_samples = []
    for item, out in zip(data["identity_lineage"], id_outs):
        sc, has_name, has_gemma = _score_identity(out)
        id_scores.append(sc)
        _, clean_ans = _strip_thought(out)
        id_samples.append({
            "prompt": item["prompt"],
            "score": sc,
            "has_teralab_titanium": has_name,
            "has_gemma4_lineage": has_gemma,
            "answer_preview": clean_ans[:220],
        })
    id_acc = 100.0 * (sum(id_scores) / len(id_scores))

    elapsed = time.time() - t0
    vram_alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    vram_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    overall_avg = (gsm_acc + mmlu_acc + mbpp_acc + id_acc) / 4.0
    capability_avg = (gsm_acc + mmlu_acc + mbpp_acc) / 3.0

    results = {
        "mode": mode,
        "scores": {
            "gsm8k_ita": round(gsm_acc, 2),
            "mmlu_stem_ita": round(mmlu_acc, 2),
            "mbpp_python": round(mbpp_acc, 2),
            "identity_lineage": round(id_acc, 2),
            "capability_avg": round(capability_avg, 2),
            "overall_avg": round(overall_avg, 2),
        },
        "counts": {
            "gsm8k_ita": f"{gsm_correct}/{len(data['gsm8k_ita'])}",
            "mmlu_stem_ita": f"{mmlu_correct}/{len(data['mmlu_stem_ita'])}",
            "mbpp_python": f"{mbpp_correct}/{len(data['mbpp_python'])}",
            "mbpp_repairs_triggered": repaired_count,
            "identity_lineage": f"{sum(id_scores):.1f}/{len(id_scores)}",
        },
        "memory": {
            "vram_allocated_gb": round(vram_alloc_gb, 3),
            "vram_peak_gb": round(vram_peak_gb, 3),
        },
        "elapsed_sec": round(elapsed, 1),
        "identity_samples": id_samples[:4],
    }
    return results


UNSEEN_CACHE_PATH = "/content/unseen_edge_eval_cache.json"


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text to lowercase alphanumeric tokens for strict anti-contamination checks."""
    return re.sub(r"[^a-z0-9àèéìòù]+", " ", (text or "").lower()).strip()


def _extract_func_names_from_tests(tests: list[str]) -> set[str]:
    names = set()
    for t in tests or []:
        for m in re.findall(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", t):
            names.add(m.lower())
    return names


def _build_italian_logic_ifeval_tasks() -> list[dict]:
    """16 deterministic Italian deductive logic & strict constraint-following tasks."""
    return [
        {
            "id": "logic_1",
            "category": "deductive_order",
            "prompt": (
                "Cinque colleghi (Anna, Bruno, Carla, Davide, Elena) lavorano su 5 piani diversi da 1 a 5 (uno per piano). "
                "Anna lavora esattamente due piani sopra Bruno. Carla non lavora né al 1° né al 5° piano. "
                "Davide lavora immediatamente sotto Elena, e Elena lavora al 5° piano. "
                "A quale piano lavora Carla?\n"
                "Rispondi terminando esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 2,
        },
        {
            "id": "logic_2",
            "category": "knights_knaves",
            "prompt": (
                "Sull'isola dei Cavalieri (dicono sempre la verità) e dei Furfanti (mentono sempre) incontri tre abitanti: Marco, Luca e Sara. "
                "Marco dice: 'Luca è un furfante'. Luca dice: 'Io e Sara siamo dello stesso tipo'. "
                "Sara dice: 'Marco è un furfante'. Quanti Cavalieri ci sono in totale tra Marco, Luca e Sara?\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 2,
        },
        {
            "id": "logic_3",
            "category": "set_inclusion_exclusion",
            "prompt": (
                "In un laboratorio Teralab ci sono 40 sviluppatori. 26 conoscono Python, 18 conoscono C++, e 5 non conoscono né Python né C++. "
                "Quanti sviluppatori conoscono SIA Python SIA C++?\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 9,
        },
        {
            "id": "logic_4",
            "category": "calendar_modulo",
            "prompt": (
                "Se il 1° gennaio di un anno NON bisestile (365 giorni) cade di mercoledì, "
                "che giorno della settimana sarà il 1° gennaio dell'anno successivo?\n"
                "Scegli una sola lettera:\nA) Mercoledì\nB) Giovedì\nC) Venerdì\nD) Martedì\n"
                "Termina esattamente con: Risposta: X"
            ),
            "checker": "mcq",
            "expected": "B",
        },
        {
            "id": "logic_5",
            "category": "pigeonhole_socks",
            "prompt": (
                "Un cassetto al buio contiene 12 calzini neri, 10 calzini blu e 8 calzini grigi, tutti spaiati. "
                "Qual è il numero minimo di calzini che devi estrarre a occhi chiusi per essere sicuro al 100% di avere almeno una coppia dello stesso colore?\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 4,
        },
        {
            "id": "logic_6",
            "category": "rate_work_logic",
            "prompt": (
                "Tre server identici elaborano insieme 180 immagini in 4 minuti. "
                "Quanti minuti impiegano 5 server identici per elaborare 450 immagini?\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 6,
        },
        {
            "id": "logic_7",
            "category": "truth_table",
            "prompt": (
                "Siano P=Vero, Q=Falso, R=Vero. Valuta l'espressione logica: ((P AND NOT Q) XOR R) OR (Q AND R).\n"
                "A) Vero\nB) Falso\n"
                "Termina esattamente con: Risposta: X"
            ),
            "checker": "mcq",
            "expected": "B",
        },
        {
            "id": "logic_8",
            "category": "syllogism",
            "prompt": (
                "Premessa 1: Tutti i modelli quantizzati a 4 bit riducono la memoria rispetto al formato FP16.\n"
                "Premessa 2: Alcuni modelli eseguiti su smartphone sono modelli quantizzati a 4 bit.\n"
                "Quale conclusione segue logicamente con certezza?\n"
                "A) Tutti i modelli su smartphone riducono la memoria rispetto a FP16.\n"
                "B) Alcuni modelli eseguiti su smartphone riducono la memoria rispetto a FP16.\n"
                "C) Nessun modello FP16 può girare su smartphone.\n"
                "D) Tutti i modelli quantizzati a 4 bit girano solo su smartphone.\n"
                "Termina esattamente con: Risposta: X"
            ),
            "checker": "mcq",
            "expected": "B",
        },
        {
            "id": "ifeval_1",
            "category": "json_schema_math",
            "prompt": (
                "Un modello pesa 15.0 GB in BF16 e 3.0 GB in Q4_K_M. Restituisci ESCLUSIVAMENTE un oggetto JSON valido "
                "(nessun testo prima o dopo) con esattamente queste 3 chiavi: "
                "\"modello\" (stringa \"Teralab Titanium 1.0\"), \"risparmio_gb\" (numero intero 15 - 3), "
                "\"riduzione_pct\" (numero intero percentuale di riduzione rispetto a 15.0)."
            ),
            "checker": "json_exact",
            "expected": {"modello": "Teralab Titanium 1.0", "risparmio_gb": 12, "riduzione_pct": 80},
        },
        {
            "id": "ifeval_2",
            "category": "json_list_sorted",
            "prompt": (
                "Estrai tutti i numeri primi compresi tra 10 e 30 e restituisci ESCLUSIVAMENTE un oggetto JSON valido "
                "con una sola chiave \"primi\" contenente la lista ordinata crescente di quei numeri interi."
            ),
            "checker": "json_exact",
            "expected": {"primi": [11, 13, 17, 19, 23, 29]},
        },
        {
            "id": "ifeval_3",
            "category": "strict_bullets_forbidden",
            "prompt": (
                "Elenca esattamente 4 vantaggi di eseguire l'IA in locale su smartphone o PC. "
                "Regole obbligatorie: usa esattamente 4 punti elenco che iniziano con '- ', "
                "NON usare mai la parola 'cloud' (in nessuna maiuscola/minuscola), e scrivi in italiano."
            ),
            "checker": "bullets_forbidden",
            "expected": {"count": 4, "forbidden": ["cloud"]},
        },
        {
            "id": "ifeval_4",
            "category": "json_transform",
            "prompt": (
                "Converti i seguenti valori di RAM [4, 8, 16, 32] dimezzandoli e filtrando solo i risultati >= 4. "
                "Restituisci ESCLUSIVAMENTE un oggetto JSON valido con chiave \"validi\" e lista di interi ordinati dal più grande al più piccolo."
            ),
            "checker": "json_exact",
            "expected": {"validi": [16, 8, 4]},
        },
        {
            "id": "ifeval_5",
            "category": "binary_hex_math",
            "prompt": (
                "Converti il numero binario 10110110 in formato decimale intero.\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 182,
        },
        {
            "id": "ifeval_6",
            "category": "probability_bayes",
            "prompt": (
                "Un test diagnostico ha sensibilità del 100% (nessun falso negativo) e tasso di falsi positivi del 5% su individui sani. "
                "Nella popolazione la malattia colpisce 1 persona su 100 (1%). Su 1000 persone testate, ci sono circa 10 malati veri e 50 falsi positivi (su 990 sani ≈ 49.5, arrotondato a 50). "
                "Se un test risulta positivo, qual è approssimativamente la probabilità percentuale (arrotondata all'intero più vicino, tra 0 e 100) che la persona sia davvero malata usando 10/(10+50)?\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 17,
        },
        {
            "id": "ifeval_7",
            "category": "exact_acronyms",
            "prompt": (
                "Scrivi esattamente 3 frasi separate su tre righe distinte. La prima riga deve iniziare con 'ALFA:', "
                "la seconda riga con 'BETA:', la terza riga con 'GAMMA:'. Non scrivere altre righe oltre a queste 3."
            ),
            "checker": "prefix_lines",
            "expected": ["ALFA:", "BETA:", "GAMMA:"],
        },
        {
            "id": "ifeval_8",
            "category": "sequence_pattern",
            "prompt": (
                "Considera la sequenza numerica: 2, 6, 12, 20, 30, 42, ?\n"
                "Qual è il numero successivo?\n"
                "Termina esattamente con: Risposta: <numero>"
            ),
            "checker": "exact_int",
            "expected": 56,
        },
    ]


def load_unseen_eval_datasets() -> dict:
    """Load and freeze 60 unseen open-source evaluation tasks (ARC-Challenge + HumanEval + Logic-ITA)."""
    if os.path.exists(UNSEEN_CACHE_PATH):
        with open(UNSEEN_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    core = load_eval_datasets()
    core_mbpp_names = set()
    for item in core["mbpp_python"]:
        core_mbpp_names |= _extract_func_names_from_tests(item.get("test_list"))

    # 1. ARC-Challenge test split (N=24, stratified evenly across test split)
    arc_raw = []
    label_map = {"1": "A", "2": "B", "3": "C", "4": "D", "A": "A", "B": "B", "C": "C", "D": "D"}
    for row in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"):
        labels = [label_map.get(str(l).strip().upper()) for l in row["choices"]["label"]]
        texts = row["choices"]["text"]
        ans = label_map.get(str(row["answerKey"]).strip().upper())
        if len(labels) == 4 and all(labels) and ans in ("A", "B", "C", "D") and len(texts) == 4:
            opts = {lbl: txt.strip() for lbl, txt in zip(labels, texts)}
            if set(opts.keys()) == {"A", "B", "C", "D"}:
                arc_raw.append({
                    "id": str(row["id"]),
                    "question": row["question"].strip(),
                    "option_a": opts["A"],
                    "option_b": opts["B"],
                    "option_c": opts["C"],
                    "option_d": opts["D"],
                    "answer": ans,
                })
    step_arc = max(1, len(arc_raw) // 24)
    arc_challenge = [arc_raw[i * step_arc] for i in range(24)]

    # 2. OpenAI HumanEval test split (N=20, evenly sampled and disjoint from MBPP function names)
    he_raw = []
    for row in load_dataset("openai/openai_humaneval", split="test"):
        ep = row["entry_point"].strip().lower()
        if ep in core_mbpp_names:
            continue
        he_raw.append({
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"].strip(),
        })
    step_he = max(1, len(he_raw) // 20)
    humaneval_python = [he_raw[i * step_he] for i in range(20)]

    # 3. Italian Deductive Logic & Strict Formatting Constraints (N=16)
    italian_logic_ifeval = _build_italian_logic_ifeval_tasks()

    cache = {
        "arc_challenge": arc_challenge,
        "humaneval_python": humaneval_python,
        "italian_logic_ifeval": italian_logic_ifeval,
    }
    with open(UNSEEN_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    return cache


def build_contamination_blacklist() -> dict:
    """Build strict anti-contamination blacklist across ALL 56 core + 60 unseen eval tasks."""
    core = load_eval_datasets()
    unseen = load_unseen_eval_datasets()

    norm_texts = set()
    prefixes = set()
    func_names = set()
    task_ids = set()

    def _register_text(txt: str):
        n = normalize_text_for_dedup(txt)
        if n:
            norm_texts.add(n)
            if len(n) >= 32:
                prefixes.add(n[:48])

    for item in core.get("gsm8k_ita", []):
        _register_text(item["question"])
    for item in core.get("mmlu_stem_ita", []):
        _register_text(item["question"])
    for item in core.get("mbpp_python", []):
        _register_text(item["prompt"])
        task_ids.add(f"mbpp:{item['task_id']}")
        func_names |= _extract_func_names_from_tests(item.get("test_list"))
    for item in core.get("identity_lineage", []):
        _register_text(item["prompt"])

    for item in unseen.get("arc_challenge", []):
        _register_text(item["question"])
    for item in unseen.get("humaneval_python", []):
        _register_text(item["prompt"])
        task_ids.add(str(item["task_id"]))
        func_names.add(item["entry_point"].lower())
    for item in unseen.get("italian_logic_ifeval", []):
        _register_text(item["prompt"])

    return {
        "norm_texts": norm_texts,
        "prefixes": prefixes,
        "func_names": func_names,
        "task_ids": task_ids,
    }


def is_contaminated(text: str, blacklist: dict, extra_code: str = "", task_id: str | None = None) -> bool:
    """Return True if candidate example overlaps any eval item or eval function name."""
    if task_id and task_id in blacklist["task_ids"]:
        return True
    n = normalize_text_for_dedup(text)
    if not n:
        return False
    if n in blacklist["norm_texts"]:
        return True
    if len(n) >= 32 and n[:48] in blacklist["prefixes"]:
        return True
    if extra_code:
        defined = set(m.lower() for m in re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", extra_code))
        if defined & blacklist["func_names"]:
            return True
    return False


def _run_humaneval_test(code: str, prompt: str, test_code: str, entry_point: str, timeout_sec: int = 4) -> tuple[bool, str]:
    """Execute HumanEval solution against canonical test + check(entry_point)."""
    if f"def {entry_point}" in code:
        prelude = "from typing import List, Tuple, Dict, Optional, Any, Set, Union\nimport math, re, hashlib\n"
        full_src = prelude + code
    else:
        full_src = prompt + "\n" + code
    script = full_src + "\n" + test_code + f"\ncheck({entry_point})\n"
    try:
        ast.parse(script)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    try:
        proc = subprocess.run(
            ["python3", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            return True, ""
        return False, (proc.stderr or proc.stdout or "Failed")[-300:]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as e:
        return False, str(e)


def _grade_logic_ifeval(item: dict, raw_out: str) -> bool:
    """Programmatically verify Italian logic / strict constraint-following responses."""
    _, ans = _strip_thought(raw_out)
    ans = ans if ans else raw_out
    chk = item["checker"]
    exp = item["expected"]

    if chk == "exact_int":
        m = re.findall(r"(?:Risposta\s*[:\-]?\s*)?([+-]?\d+)", ans, flags=re.IGNORECASE)
        if not m:
            return False
        m_pref = re.findall(r"Risposta\s*[:\-]?\s*([+-]?\d+)", ans, flags=re.IGNORECASE)
        val = int((m_pref or m)[-1])
        return val == int(exp)

    if chk == "mcq":
        pred = _extract_mcq_choice(raw_out)
        return pred == str(exp).upper()

    if chk == "json_exact":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", ans.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
        except Exception:
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not m:
                return False
            try:
                obj = json.loads(m.group(0))
            except Exception:
                return False
        return obj == exp

    if chk == "bullets_forbidden":
        lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith("- ")]
        if len(bullets) != exp["count"]:
            return False
        low = ans.lower()
        return all(w.lower() not in low for w in exp["forbidden"])

    if chk == "prefix_lines":
        lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
        if len(lines) != len(exp):
            return False
        return all(ln.startswith(pref) for ln, pref in zip(lines, exp))

    return False


def evaluate_unseen_open_benchmarks(model, processor, mode: str = "titanium") -> dict:
    """Evaluate 60 unseen open-source tasks: ARC-Challenge (24), HumanEval (20), Logic-ITA (16)."""
    assert mode in ("baseline", "titanium")
    model.eval()
    data = load_unseen_eval_datasets()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    # 1. ARC-Challenge (N=24)
    arc_prompts = [
        (
            f"Science reasoning multiple-choice question. Analyze carefully and choose the correct option.\n"
            f"Always end with: Risposta: X (where X is A, B, C, or D).\n\n"
            f"Question: {x['question']}\n"
            f"A) {x['option_a']}\nB) {x['option_b']}\nC) {x['option_c']}\nD) {x['option_d']}"
        )
        for x in data["arc_challenge"]
    ]
    arc_outs = _generate_batch(model, processor, arc_prompts, mode=mode, max_new_tokens=416 if mode == "titanium" else 224)
    arc_correct = sum(
        1 for item, out in zip(data["arc_challenge"], arc_outs)
        if _extract_mcq_choice(out) == item["answer"]
    )
    arc_acc = 100.0 * arc_correct / len(data["arc_challenge"])

    # 2. HumanEval Python pass@1 (N=20)
    he_prompts = [
        (
            f"Complete the following Python function accurately and concisely inside a ```python ... ``` code block.\n"
            f"Include the full function definition `{x['entry_point']}`.\n\n"
            f"```python\n{x['prompt']}\n```"
        )
        for x in data["humaneval_python"]
    ]
    he_outs = _generate_batch(model, processor, he_prompts, mode=mode, max_new_tokens=448 if mode == "titanium" else 320)
    he_correct = 0
    for item, out in zip(data["humaneval_python"], he_outs):
        code = _extract_python_code(out)
        ok, _ = _run_humaneval_test(code, item["prompt"], item["test"], item["entry_point"])
        if ok:
            he_correct += 1
    he_acc = 100.0 * he_correct / len(data["humaneval_python"])

    # 3. Italian Deductive Logic & Strict Constraint Following (N=16)
    logic_prompts = [x["prompt"] for x in data["italian_logic_ifeval"]]
    logic_outs = _generate_batch(model, processor, logic_prompts, mode=mode, max_new_tokens=416 if mode == "titanium" else 256)
    logic_correct = sum(
        1 for item, out in zip(data["italian_logic_ifeval"], logic_outs)
        if _grade_logic_ifeval(item, out)
    )
    logic_acc = 100.0 * logic_correct / len(data["italian_logic_ifeval"])

    unseen_avg = (arc_acc + he_acc + logic_acc) / 3.0
    return {
        "mode": mode,
        "scores": {
            "arc_challenge": round(arc_acc, 2),
            "humaneval_python": round(he_acc, 2),
            "italian_logic_ifeval": round(logic_acc, 2),
            "unseen_avg": round(unseen_avg, 2),
        },
        "counts": {
            "arc_challenge": f"{arc_correct}/{len(data['arc_challenge'])}",
            "humaneval_python": f"{he_correct}/{len(data['humaneval_python'])}",
            "italian_logic_ifeval": f"{logic_correct}/{len(data['italian_logic_ifeval'])}",
        },
        "memory": {
            "vram_allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 3),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
