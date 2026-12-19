#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
source phase-env.sh

echo "== Ruff =="
ruff check src tests scripts
ruff format --check src tests scripts

echo "== Unit tests =="
python -W error::RuntimeWarning -m unittest discover -s tests -q

echo "== Dependency compatibility =="
uv pip check --python .venv/bin/python

echo "== Report artifact =="
python -W error::RuntimeWarning -m scripts.build_report --check

echo "== Supplied file integrity =="
shasum -a 256 -c supplied-files.sha256

echo "== Frozen output integrity and schema =="
python -W error::RuntimeWarning - <<'PY'
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

root = Path.cwd()
summary = json.loads((root / "results/phase5/prediction_summary.json").read_text())
replay = json.loads((root / "results/phase7/reproduction_verification.json").read_text())
predictions = pd.read_csv(root / "outputs/validation_predictions.csv")
template = pd.read_csv(root / "validation-predictions-template.csv")
assert predictions.columns.tolist() == ["load_id", "predicted_rate"]
assert len(predictions) == 12000
assert predictions["load_id"].is_unique
assert predictions["load_id"].equals(template["load_id"])
rates = predictions["predicted_rate"].to_numpy()
assert np.isfinite(rates).all() and (rates > 0).all()

chart = pd.read_csv(root / "outputs/december_chart_inputs.csv")
chart_template = pd.read_csv(root / "december-chart-inputs.csv")
assert chart.columns.equals(chart_template.columns)
assert len(chart) == 31 and chart["date"].is_unique
expected_dates = pd.date_range("2025-12-01", "2025-12-31").strftime("%Y-%m-%d").tolist()
assert chart["date"].tolist() == expected_dates
assert chart.drop(columns="predicted_rate").equals(
    chart_template.drop(columns="predicted_rate")
)
chart_rates = chart["predicted_rate"].to_numpy()
assert np.isfinite(chart_rates).all() and (chart_rates > 0).all()

for filename, expected in summary["prediction_files"].items():
    path = root / "outputs" / filename
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, f"Frozen checksum mismatch: {filename}"
assert replay["outputs_match"]
assert replay["replay_output_hashes"] == summary["prediction_files"]
assert replay["frozen_output_hashes"] == summary["prediction_files"]

private_inputs = {
    "train-test.csv",
    "validation.csv",
    "validation-predictions-template.csv",
    "december-chart-inputs.csv",
    "freight-rate-ml-assessment-1-.pdf",
    "PLAN.md",
    "CHATGPT_PROMPT.md",
}
tracked = set(
    subprocess.run(
        ["git", "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
)
assert not (tracked & private_inputs), f"Assessment data tracked in Git: {tracked & private_inputs}"
required_artifacts = {
    "README.md",
    "reports/spotter_freight_rate_report.pdf",
    "results/phase7/reproduction_verification.json",
    "outputs/validation_predictions.csv",
    "outputs/december_chart_inputs.csv",
    "scorer_results/candidate_december.png",
}
assert required_artifacts <= tracked, f"Missing reviewer artifacts from Git: {required_artifacts - tracked}"
print("12,000 ordered validation rows and 31 December dates verified")
print("Both frozen prediction SHA-256 values match prediction_summary.json")
print("Raw assessment inputs and private planning files are excluded from Git")
print("The report, prediction outputs, scorer chart and README are tracked")
PY

echo "== Original scorer =="
python score.py \
    --predictions outputs/validation_predictions.csv \
    --december-predictions outputs/december_chart_inputs.csv

echo "Submission preflight passed."
