"""Deterministic detection and persistence helpers for synthetic honeypot profiles."""

from .detector import (
    HoneypotResult,
    detect_honeypot,
    detect_honeypots,
    load_honeypot_ids,
    save_honeypot_ids,
)

__all__ = [
    "HoneypotResult",
    "detect_honeypot",
    "detect_honeypots",
    "load_honeypot_ids",
    "save_honeypot_ids",
]
