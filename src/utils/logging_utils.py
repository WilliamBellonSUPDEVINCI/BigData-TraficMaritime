"""Configuration homogène du module ``logging`` (console + fichier)."""
from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_CONFIGURED = False


def setup_logging(level: int = logging.INFO, log_dir: Path | None = None) -> None:
    """Configure le logger racine une seule fois (idempotent)."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        handlers.append(logging.FileHandler(log_dir / f"pipeline_{stamp}.log", encoding="utf-8"))
    logging.basicConfig(level=level, format=_FORMAT, handlers=handlers, force=True)
    for noisy in ("urllib3", "google", "websockets", "matplotlib", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Raccourci : logger nommé."""
    return logging.getLogger(name)


def new_run_id(prefix: str) -> str:
    """Identifiant unique d'exécution, ex. ``batch_20250220T101500_ab12cd``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"
