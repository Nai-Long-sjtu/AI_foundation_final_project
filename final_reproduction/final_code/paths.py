"""Paths shared by the reproduction scripts."""

from pathlib import Path

FINAL_CODE = Path(__file__).resolve().parent
PROJECT = FINAL_CODE.parent
MODEL_DIR = PROJECT / "model"
EXPERIMENTS = PROJECT / "results"
EXTERNAL_EXPERIMENT = PROJECT / "assets"
