"""Verify dependencies can fit and predict a tiny synthetic example."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor


def main() -> None:
    x = np.arange(24).reshape(12, 2)
    y = np.arange(12, dtype=float)
    models = [
        Ridge(),
        CatBoostRegressor(
            iterations=2,
            random_seed=42,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        ),
        LGBMRegressor(
            n_estimators=2,
            min_child_samples=2,
            random_state=42,
            n_jobs=2,
            verbosity=-1,
        ),
        XGBRegressor(n_estimators=2, random_state=42, n_jobs=2),
    ]
    results = {}
    for model in models:
        model.fit(x, y)
        assert np.isfinite(model.predict(x)).all()
        results[type(model).__name__] = "passed"
        print(type(model).__name__, "synthetic environment smoke test passed")
    summary = {
        "test_data": "synthetic only; no assessment data used",
        "package_versions": {
            pkg: version(pkg)
            for pkg in (
                "numpy",
                "pandas",
                "matplotlib",
                "scikit-learn",
                "catboost",
                "lightgbm",
                "xgboost",
            )
        },
        "model_fit_predict_checks": results,
    }
    path = Path(__file__).resolve().parents[1] / "results" / "phase1_environment.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
