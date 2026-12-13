"""Paths shared by the reproduction scripts."""

from pathlib import Path

FINAL_CODE = Path(__file__).resolve().parent
MODEL_DIR = FINAL_CODE / "model"
PROJECT = FINAL_CODE.parent
EXPERIMENTS = PROJECT / "try_model"
EXTERNAL_EXPERIMENT = EXPERIMENTS / "external_methods"
