"""Retries avec backoff exponentiel pour les appels réseau."""
from __future__ import annotations

import logging
from typing import Any

import requests
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger(__name__)


class ClientHTTPError(Exception):
    """Erreur client HTTP (4xx, ex. 403/404) : inutile de réessayer."""

    def __init__(self, status: int, url: str) -> None:
        super().__init__(f"HTTP {status} pour {url}")
        self.status = status


RETRYABLE = (requests.ConnectionError, requests.Timeout, requests.HTTPError)


def backoff_delay(attempt: int, initial: float, maximum: float) -> float:
    """Délai exponentiel borné : initial * 2^attempt, plafonné à ``maximum``."""
    return float(min(maximum, initial * (2 ** max(attempt, 0))))


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    retry=retry_if_exception_type(RETRYABLE),
    before_sleep=before_sleep_log(log, logging.WARNING),
)
def http_get(url: str, params: dict | None = None, timeout: float = 60,
             stream: bool = False, **kwargs: Any) -> requests.Response:
    """GET HTTP avec retries sur erreurs transitoires (réseau, 5xx, 429).

    Lève :class:`ClientHTTPError` (sans retry) pour un statut 4xx.
    """
    resp = requests.get(url, params=params, timeout=timeout, stream=stream, **kwargs)
    if resp.status_code >= 500 or resp.status_code == 429:
        resp.raise_for_status()
    if resp.status_code >= 400:
        raise ClientHTTPError(resp.status_code, url)
    return resp
