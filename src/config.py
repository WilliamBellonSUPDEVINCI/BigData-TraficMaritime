"""Chargement de la configuration centralisée (config/config.yaml + .env).

Les valeurs de la forme ``${VAR}`` ou ``${VAR:defaut}`` dans le YAML sont
remplacées par les variables d'environnement. Les secrets ne sont jamais
stockés dans le YAML : ils sont lus via :func:`get_secret` (Secrets Colab
puis variables d'environnement / fichier ``.env``).
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = ROOT / "config" / "config.yaml"
_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::([^}]*))?\}")


def _load_dotenv() -> None:
    """Charge le fichier .env à la racine du dépôt s'il existe."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv absent
        return
    env_file = ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


def _expand(value: Any) -> Any:
    """Remplace récursivement les motifs ${VAR:defaut} par l'environnement."""
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1)) or (m.group(2) or "")
        expanded = _ENV_PATTERN.sub(repl, value)
        return expanded if expanded != "" else None
    return value


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    """Lit et renvoie la configuration (mise en cache)."""
    _load_dotenv()
    cfg_path = Path(path) if path else CONFIG_PATH
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _expand(raw)


def get(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    """Accès par clé pointée : ``get(cfg, "bigquery.datasets.raw")``."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def zone(cfg: dict) -> dict:
    """Renvoie le preset de zone actif (bounding boxes, ports cibles...)."""
    name = cfg["zone"]["active"]
    preset = dict(cfg["zone"]["presets"][name])
    preset["name"] = name
    return preset


def path(cfg: dict, key: str) -> Path:
    """Chemin absolu d'une entrée de ``paths`` (créé si besoin)."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def in_colab() -> bool:
    """Vrai si le code s'exécute dans Google Colab."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def export_secrets_to_env(names: tuple[str, ...] = ("GCP_PROJECT_ID", "BQ_LOCATION", "BQ_MODE")) -> None:
    """Copie les Secrets Colab non sensibles dans l'environnement (lus par le YAML).

    La clé AISStream n'est PAS exportée : elle est lue à la demande par
    :func:`get_secret`. À appeler avant le premier :func:`load_config`.
    """
    for name in names:
        if not os.environ.get(name):
            value = get_secret(name)
            if value:
                os.environ[name] = value
    load_config.cache_clear()


def get_secret(name: str) -> str | None:
    """Lit un secret : Secrets Colab d'abord, puis environnement / .env.

    La valeur n'est jamais affichée ni journalisée.
    """
    if in_colab():
        try:
            from google.colab import userdata
            value = userdata.get(name)
            if value:
                return value
        except Exception:  # secret absent ou accès non autorisé
            pass
    _load_dotenv()
    return os.environ.get(name) or None
