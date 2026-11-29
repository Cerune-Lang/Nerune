"""Export deterministic Python-trained ReLU MLP fixtures for the Rust bidirectional compiler harness.

Generates two trained models using the existing Phase 5a training routine:
  1. python_trained_hinge_2d.json: 2D 3-hinge piecewise-linear MSE trained ReLU MLP (h=12).
  2. python_trained_curved_2d.json: 2D smooth curved non-piecewise-linear MSE trained ReLU MLP (h=16).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[2] / "model_semantic_ir"
sys.path.insert(0, str(EXP_DIR))

from phase5a_noisy_curved import train_noisy_nd_regression  # noqa: E402


def hinge_2d_oracle(X: np.ndarray) -> np.ndarray:
    y = (
        0.25
        + 1.5 * np.maximum(0.0, X[:, 0] - 0.20)
        - 1.2 * np.maximum(0.0, -X[:, 0] - 0.30)
        + 1.0 * np.maximum(0.0, X[:, 1] - 0.15)
    )
    return y[:, None]


def curved_2d_oracle(X: np.ndarray) -> np.ndarray:
    y = 0.3 + 0.9 * (X[:, 0] ** 2) - 0.7 * np.tanh(2.0 * X[:, 1]) + 0.4 * (X[:, 0] * X[:, 1])
    return y[:, None]


def export_model(name: str, oracle_fn, h: int, seed: int, out_path: Path) -> None:
    model, info = train_noisy_nd_regression(
        oracle_fn=oracle_fn,
        d=2,
        h=h,
        seed=seed,
        noise_sigma=0.0,
        n_train=2500,
        l2_reg=1e-4,
        adam_steps=300,
        lbfgs_maxiter=350,
    )
    payload = {
        "name": name,
        "origin": "python_trained_phase5a_trainer",
        "seed": seed,
        "train_info": info,
        "d_in": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "w1": model.W1.ravel().tolist(),
        "b1": model.b1.tolist(),
        "w2": model.W2[0].tolist(),
        "b2": float(model.b2[0]),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {name}: h={h}, val_mae={info['clean_val_mae']:.6f} -> {out_path}")


def main() -> None:
    fixtures_dir = Path(__file__).resolve().parent
    export_model(
        "python_trained_hinge_2d",
        hinge_2d_oracle,
        h=12,
        seed=2026601,
        out_path=fixtures_dir / "python_trained_hinge_2d.json",
    )
    export_model(
        "python_trained_curved_2d",
        curved_2d_oracle,
        h=16,
        seed=2026602,
        out_path=fixtures_dir / "python_trained_curved_2d.json",
    )


if __name__ == "__main__":
    main()
