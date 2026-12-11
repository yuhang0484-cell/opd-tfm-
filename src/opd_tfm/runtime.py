"""Pinned training runtime shared by the launcher and checkpoint exporter."""

import subprocess
from pathlib import Path

VERL_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"


def batches_per_round(schedule):
    return (schedule or {}).get("batches_per_round", 1)


def check_verl(checkout):
    import verl

    checkout = Path(checkout).resolve(strict=True)
    if not Path(verl.__file__).resolve().is_relative_to(checkout):
        raise ValueError("Run using the Python environment from the pinned veRL source checkout")
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if rev != VERL_COMMIT:
        raise ValueError(f"Expected veRL revision {VERL_COMMIT}, got {rev}")
    return checkout
