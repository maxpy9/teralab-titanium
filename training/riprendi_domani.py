"""
Ripresa rapida da Google Drive per Teralab Titanium 1.0.
Usato automaticamente dalla cella Fase 9 del notebook Colab oppure importabile in Python.
"""

from __future__ import annotations

import os
import shutil
import sys


def resolve_drive_backup_dir() -> str:
    """Locate Teralab-Titanium-1.0 backup directory inside mounted Google Drive."""
    for root in ("/content/drive/MyDrive", "/content/drive/Il mio Drive"):
        candidate = os.path.join(root, "Teralab-Titanium-1.0")
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Cartella 'Teralab-Titanium-1.0' non trovata su Google Drive. "
        "Assicurati di aver montato /content/drive ed eseguito prima il salvataggio (Fase 8)."
    )


def restore_from_drive(target_dir: str = "/content/teralab-titanium-1.0") -> str:
    """Restore Teralab Titanium 1.0 model files and workspace scripts from Google Drive into /content."""
    backup_dir = resolve_drive_backup_dir()
    model_src = os.path.join(backup_dir, "teralab-titanium-1.0")
    work_src = os.path.join(backup_dir, "workspace")

    if os.path.exists(model_src):
        shutil.copytree(model_src, target_dir, dirs_exist_ok=True)
    if os.path.exists(work_src):
        for fname in os.listdir(work_src):
            src_file = os.path.join(work_src, fname)
            dst_file = os.path.join("/content", fname)
            if os.path.isfile(src_file) and not os.path.exists(dst_file):
                shutil.copy2(src_file, dst_file)

    return target_dir


def restore_and_load(load_gpu_model: bool = True):
    """Restore from Google Drive if needed and optionally return a ready TeralabTitanium engine."""
    target_dir = "/content/teralab-titanium-1.0"
    if not os.path.exists(os.path.join(target_dir, "adapter_model.safetensors")):
        restore_from_drive(target_dir)

    if target_dir not in sys.path:
        sys.path.insert(0, target_dir)

    if not load_gpu_model:
        return None

    from teralab_titanium import TeralabTitanium

    return TeralabTitanium(adapter_dir=target_dir)
