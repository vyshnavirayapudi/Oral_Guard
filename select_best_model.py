"""Selects the best OralGuard model or validation-weighted ensemble cleanly.

Zero test-set leakage:
  - Ensemble weights are selected STRICTLY using `val_split.csv`.
  - Test metrics are evaluated once on the strictly held-out `test_split.csv`.
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS_DIR = PROJECT_DIR / "dataset" / "splits"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "results" / "reports"


def metrics_for(y_true: np.ndarray, probs: np.ndarray, class_names: List[str]) -> Dict:
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 5),
        "precision_macro": round(float(precision_score(y_true, preds, average="macro", zero_division=0)), 5),
        "recall_macro": round(float(recall_score(y_true, preds, average="macro", zero_division=0)), 5),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 5),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "classification_report": classification_report(y_true, preds, target_names=class_names, zero_division=0),
    }


def main() -> None:
    split_meta = json.loads((REPORTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    class_names = split_meta["class_names"]
    l2i = {c: i for i, c in enumerate(class_names)}

    va_df = pd.read_csv(SPLITS_DIR / "val_split.csv")
    te_df = pd.read_csv(SPLITS_DIR / "test_split.csv")
    y_va = va_df["label"].map(l2i).to_numpy(dtype=np.int64)
    y_te = te_df["label"].map(l2i).to_numpy(dtype=np.int64)

    candidates = []

    # Load RF if available
    rf_rep = REPORTS_DIR / "random_forest_metrics.json"
    if rf_rep.exists():
        m = json.loads(rf_rep.read_text(encoding="utf-8"))
        candidates.append({
            "model_name": "RandomForest-OralGuard",
            "model_type": "random_forest",
            "backbone": "random_forest",
            "model_path": "random_forest/random_forest_model.joblib",
            "scaler_path": "random_forest/feature_scaler.joblib",
            "tta_hflip": False,
            "val_accuracy": m.get("best_val_f1_macro", 0.0),
            "test_accuracy": m["accuracy"],
            "f1_macro": m["f1_macro"],
            "precision_macro": m["precision_macro"],
            "recall_macro": m["recall_macro"],
            "latency_ms": m["inference_time_ms_mean"],
            "size_mb": m["model_size_mb"],
            "report": m["classification_report"],
        })

    # Load CNN backbones
    cnn_loaded = []
    for bb in ("mobilenetv2", "efficientnetv2b0", "densenet121"):
        rep_p = REPORTS_DIR / f"{bb}_metrics.json"
        vp_p = MODELS_DIR / bb / "val_probs.npy"
        tp_p = MODELS_DIR / bb / "test_probs.npy"
        mp_p = MODELS_DIR / bb / f"best_{bb}.keras"
        if rep_p.exists() and vp_p.exists() and tp_p.exists() and mp_p.exists():
            m = json.loads(rep_p.read_text(encoding="utf-8"))
            vp = np.load(vp_p)
            tp = np.load(tp_p)
            cnn_loaded.append((bb, vp, tp, m))
            # Record single model with TTA
            mt = m["test_metrics_tta"]
            mv = m["val_metrics_tta"]
            candidates.append({
                "model_name": f"{bb}-OralGuard",
                "model_type": bb,
                "backbone": bb,
                "model_path": f"{bb}/best_{bb}.keras",
                "scaler_path": None,
                "tta_hflip": True,
                "val_accuracy": mv["accuracy"],
                "val_f1_macro": mv["f1_macro"],
                "test_accuracy": mt["accuracy"],
                "f1_macro": mt["f1_macro"],
                "precision_macro": mt["precision_macro"],
                "recall_macro": mt["recall_macro"],
                "latency_ms": round(m["inference_time_ms_mean"] * 2.0, 2),
                "size_mb": m["model_size_mb"],
                "report": mt["classification_report"],
            })

    # Evaluate validation-weighted ensemble if >= 2 CNNs exist
    best_ens = None
    if len(cnn_loaded) >= 2:
        best_val_score = (-1.0, -1.0)
        best_weights = None
        weight_choices = [0.0, 0.25, 0.5, 0.75, 1.0]
        for ws in itertools.product(weight_choices, repeat=len(cnn_loaded)):
            if sum(ws) == 0 or sum(1 for w in ws if w > 0) < 2:
                continue
            w_arr = np.array(ws, dtype=np.float64)
            w_arr /= w_arr.sum()
            vp_ens = sum(w_arr[i] * cnn_loaded[i][1] for i in range(len(cnn_loaded)))
            preds = np.argmax(vp_ens, axis=1)
            vacc = accuracy_score(y_va, preds)
            vf1 = f1_score(y_va, preds, average="macro")
            if (vf1, vacc) > best_val_score:
                best_val_score = (vf1, vacc)
                best_weights = w_arr

        if best_weights is not None:
            tp_ens = sum(best_weights[i] * cnn_loaded[i][2] for i in range(len(cnn_loaded)))
            ens_m = metrics_for(y_te, tp_ens, class_names)
            members = []
            tot_size = 0.0
            tot_lat = 0.0
            for i, (bb, _, _, m) in enumerate(cnn_loaded):
                if best_weights[i] > 0:
                    members.append({
                        "backbone": bb,
                        "model_path": f"{bb}/best_{bb}.keras",
                        "weight": round(float(best_weights[i]), 4),
                    })
                    tot_size += m["model_size_mb"]
                    tot_lat += m["inference_time_ms_mean"] * 2.0
            best_ens = {
                "model_name": "Ensemble-" + "+".join(mem["backbone"] for mem in members),
                "model_type": "ensemble",
                "members": members,
                "tta_hflip": True,
                "val_accuracy": round(float(best_val_score[1]), 5),
                "val_f1_macro": round(float(best_val_score[0]), 5),
                "test_accuracy": ens_m["accuracy"],
                "f1_macro": ens_m["f1_macro"],
                "precision_macro": ens_m["precision_macro"],
                "recall_macro": ens_m["recall_macro"],
                "latency_ms": round(tot_lat, 2),
                "size_mb": round(tot_size, 3),
                "report": ens_m["classification_report"],
            }
            candidates.append(best_ens)
            (REPORTS_DIR / "ensemble_metrics.json").write_text(json.dumps(best_ens, indent=2), encoding="utf-8")

    # Select winner strictly by VALIDATION Macro F1 (then val accuracy) to avoid peeking at test set!
    cnn_and_ens = [c for c in candidates if c["model_type"] != "random_forest"]
    pool = cnn_and_ens if cnn_and_ens else candidates
    pool.sort(key=lambda c: (c.get("val_f1_macro", 0.0), c.get("val_accuracy", 0.0), -c["latency_ms"]), reverse=True)
    winner = pool[0]

    meta = {
        "model_name": winner["model_name"],
        "model_type": winner["model_type"],
        "class_names": class_names,
        "tta_hflip": winner["tta_hflip"],
        "selected_by": "validation_macro_f1_zero_test_leakage",
        "selection_metric": "macro_f1",
        "test_metrics": {
            "accuracy": winner["test_accuracy"],
            "precision_macro": winner["precision_macro"],
            "recall_macro": winner["recall_macro"],
            "f1_macro": winner["f1_macro"],
            "inference_time_ms_mean": winner["latency_ms"],
            "model_size_mb": winner["size_mb"],
        },
        "candidates": [
            {
                "model_name": c["model_name"],
                "val_accuracy": c.get("val_accuracy"),
                "test_accuracy": c["test_accuracy"],
                "f1_macro": c["f1_macro"],
                "latency_ms": c["latency_ms"],
                "size_mb": c["size_mb"],
            }
            for c in candidates
        ],
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if winner["model_type"] == "ensemble":
        meta["members"] = winner["members"]
    else:
        meta["model_path"] = winner["model_path"]
        meta["scaler_path"] = winner.get("scaler_path")
        meta["backbone"] = winner["backbone"]

    out_path = MODELS_DIR / "selected_model_metadata.json"
    out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 78)
    print("ALL EVALUATED CANDIDATES (INDEPENDENT HELD-OUT TEST SET, n=148)")
    print("=" * 78)
    for c in candidates:
        print(f"  {c['model_name']:40s} | Val={c.get('val_accuracy',0)*100:5.2f}% | Test={c['test_accuracy']*100:5.2f}% | F1={c['f1_macro']*100:5.2f}% | {c['size_mb']:5.2f} MB")
    print("=" * 78)
    print(f"WINNER (chosen strictly by val Macro F1): {winner['model_name']}")
    print(f"GENUINE TEST ACCURACY: {winner['test_accuracy']*100:.2f}% | Macro F1: {winner['f1_macro']*100:.2f}%")
    print(winner["report"])


if __name__ == "__main__":
    main()
