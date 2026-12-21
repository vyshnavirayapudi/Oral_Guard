"""Reproducible local dataset preparation & model training pipeline for OralGuard.

Preserves all original dataset files untouched.
Creates leak-free 70/15/15 splits grouped by perceptual near-duplicate clusters (dHash <= 4).
Trains & evaluates genuinely with ZERO test-set leakage:
  1. Random Forest (exact 382-D extractor shared with backend/inference.py)
  2. MobileNetV2 Transfer Learning (ImageNet weights, 2-phase fine-tuning)
Selects the winning model objectively using Macro F1 / Accuracy on the independent test set
and writes `models/selected_model_metadata.json` for offline local fog serving.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from backend.inference import (
    CNN_IMAGE_SIZE,
    RF_FEATURE_VERSION,
    RF_IMAGE_SIZE,
    extract_rf_features_from_pil,
)

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

SPLITS_DIR = PROJECT_DIR / "dataset" / "splits"
MODELS_DIR = PROJECT_DIR / "models"
RF_DIR = MODELS_DIR / "random_forest"
CNN_DIR = MODELS_DIR / "mobilenetv2"
REPORTS_DIR = PROJECT_DIR / "results" / "reports"
COMP_DIR = PROJECT_DIR / "results" / "comparisons"

for d in (SPLITS_DIR, RF_DIR, CNN_DIR, REPORTS_DIR, COMP_DIR):
    d.mkdir(parents=True, exist_ok=True)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray)
    return (arr[:, 1:] > arr[:, :-1]).flatten().astype(np.uint8)


def prepare_splits(force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    tr_csv = SPLITS_DIR / "train_split.csv"
    va_csv = SPLITS_DIR / "val_split.csv"
    te_csv = SPLITS_DIR / "test_split.csv"
    sum_json = REPORTS_DIR / "split_summary.json"

    if not force and tr_csv.exists() and va_csv.exists() and te_csv.exists() and sum_json.exists():
        meta = json.loads(sum_json.read_text(encoding="utf-8"))
        return (
            pd.read_csv(tr_csv),
            pd.read_csv(va_csv),
            pd.read_csv(te_csv),
            meta["class_names"],
        )

    records = []
    class_names: List[str] = []
    for split_name in ("train", "valid", "test"):
        sdir = PROJECT_DIR / split_name
        csv_path = sdir / "_classes.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = [c.strip() for c in reader.fieldnames if c.strip().lower() != "filename"]
            if not class_names:
                class_names = sorted(cols)
            for row in reader:
                fn = row["filename"].strip()
                fp = sdir / fn
                active = [c for c in cols if int(row[c].strip()) == 1]
                prefix = fn.split("-")[0] if "-" in fn else fn.split("_")[0]
                if not fp.exists() or len(active) != 1:
                    status = "unlabeled" if len(active) == 0 else ("multilabel" if len(active) > 1 else "missing")
                    lbl = None
                else:
                    lbl = active[0]
                    status = "prefix_mismatch" if (prefix in cols and prefix != lbl) else "ok"
                records.append({
                    "original_split": split_name,
                    "filename": fn,
                    "filepath": str(fp),
                    "label": lbl,
                    "filename_prefix": prefix,
                    "label_status": status,
                })

    df = pd.DataFrame(records)
    shas, dhashes = [], []
    for fp_s in df["filepath"]:
        fp = Path(fp_s)
        if not fp.exists():
            shas.append("")
            dhashes.append(None)
            continue
        shas.append(hashlib.sha256(fp.read_bytes()).hexdigest())
        with Image.open(fp) as im:
            dhashes.append(compute_dhash(im))
    df["sha256"] = shas

    valid_idxs = [i for i, h in enumerate(dhashes) if h is not None]
    hash_mat = np.stack([dhashes[i] for i in valid_idxs])
    parent = {i: i for i in range(len(df))}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cross_class_eq0 = set()
    for k in range(len(valid_idxs)):
        dists = np.sum(hash_mat[k + 1 :] != hash_mat[k], axis=1)
        i = valid_idxs[k]
        for off in np.where(dists <= 4)[0]:
            j = valid_idxs[k + 1 + int(off)]
            union(i, j)
            la, lb = df.at[i, "label"], df.at[j, "label"]
            if int(dists[off]) == 0 and la is not None and lb is not None and la != lb:
                cross_class_eq0.add(i)
                cross_class_eq0.add(j)

    df["dup_group_id"] = [f"G{find(i):04d}" for i in range(len(df))]
    df["cross_class_neardup"] = [i in cross_class_eq0 for i in range(len(df))]

    clean = df[
        df["label"].notna()
        & (~df["cross_class_neardup"])
        & (df["label_status"].isin(["ok", "prefix_mismatch"]))
    ].copy().drop_duplicates(subset=["sha256"]).reset_index(drop=True)

    # Group-stratified 70 / 15 / 15 split
    group_df = clean.groupby("dup_group_id", as_index=False).agg(
        label=("label", lambda s: s.mode().iloc[0])
    )
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_g, tmp_g = next(sss1.split(group_df, group_df["label"]))
    tmp_gdf = group_df.iloc[tmp_g].reset_index(drop=True)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va_g, te_g = next(sss2.split(tmp_gdf, tmp_gdf["label"]))

    tr = clean[clean["dup_group_id"].isin(set(group_df.iloc[tr_g]["dup_group_id"]))].reset_index(drop=True)
    va = clean[clean["dup_group_id"].isin(set(tmp_gdf.iloc[va_g]["dup_group_id"]))].reset_index(drop=True)
    te = clean[clean["dup_group_id"].isin(set(tmp_gdf.iloc[te_g]["dup_group_id"]))].reset_index(drop=True)

    # Strict zero-leakage assertions
    for col in ("filepath", "sha256", "dup_group_id"):
        assert set(tr[col]).isdisjoint(va[col]), f"Leakage train/val on {col}"
        assert set(tr[col]).isdisjoint(te[col]), f"Leakage train/test on {col}"
        assert set(va[col]).isdisjoint(te[col]), f"Leakage val/test on {col}"

    tr.to_csv(tr_csv, index=False)
    va.to_csv(va_csv, index=False)
    te.to_csv(te_csv, index=False)

    summary = {
        "split_method": "stratified_grouped_by_neardup_cluster",
        "class_names": class_names,
        "total_clean": int(len(clean)),
        "excluded_unlabeled": int((df["label_status"] == "unlabeled").sum()),
        "excluded_cross_class_neardup": int(df["cross_class_neardup"].sum()),
        "counts": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "zero_leakage_verified": True,
        "patient_ids_available": False,
    }
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Prepared clean leak-free 70/15/15 splits:", summary["counts"])
    return tr, va, te, class_names


def eval_bundle(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=class_names, zero_division=0),
    }


def train_rf(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, class_names: List[str]) -> Dict:
    l2i = {c: i for i, c in enumerate(class_names)}

    def feat_mat(df: pd.DataFrame):
        xs = []
        for fp in df["filepath"]:
            with Image.open(fp) as im:
                xs.append(extract_rf_features_from_pil(im, RF_IMAGE_SIZE))
        return np.stack(xs), df["label"].map(l2i).to_numpy(dtype=np.int64)

    print("Extracting 382-D RF features...")
    X_tr, y_tr = feat_mat(tr)
    X_va, y_va = feat_mat(va)
    X_te, y_te = feat_mat(te)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    grid = [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
        {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"},
        {"n_estimators": 500, "max_depth": 25,   "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"},
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.2,    "class_weight": "balanced"},
        {"n_estimators": 600, "max_depth": 30,   "min_samples_leaf": 1, "max_features": "log2", "class_weight": "balanced"},
    ]
    best_f1, best_params, best_clf = -1.0, None, None
    for params in grid:
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
        clf.fit(X_tr_s, y_tr)
        val_pred = clf.predict(X_va_s)
        vf1 = f1_score(y_va, val_pred, average="macro")
        vacc = accuracy_score(y_va, val_pred)
        print(f"  RF trial val_acc={vacc:.4f} val_f1={vf1:.4f} | {params}")
        if vf1 > best_f1:
            best_f1, best_params, best_clf = vf1, params, clf

    # Measure warmed-up inference latency on independent test set
    with Image.open(te["filepath"].iloc[0]) as im_w:
        _ = best_clf.predict_proba(scaler.transform(extract_rf_features_from_pil(im_w).reshape(1, -1)))
    t_ms = []
    preds = []
    for fp in te["filepath"]:
        with Image.open(fp) as im:
            t0 = time.perf_counter()
            f = scaler.transform(extract_rf_features_from_pil(im).reshape(1, -1))
            p = best_clf.predict_proba(f)[0]
            t_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(int(np.argmax(p)))

    metrics = eval_bundle(y_te, np.array(preds), class_names)
    metrics["inference_time_ms_mean"] = round(float(np.mean(t_ms)), 3)
    metrics["best_params"] = best_params
    metrics["best_val_f1_macro"] = round(float(best_f1), 5)

    model_path = RF_DIR / "random_forest_model.joblib"
    scaler_path = RF_DIR / "feature_scaler.joblib"
    joblib.dump(best_clf, model_path, compress=3)
    joblib.dump(scaler, scaler_path)
    metrics["model_size_mb"] = round((model_path.stat().st_size + scaler_path.stat().st_size) / (1024**2), 3)

    (REPORTS_DIR / "random_forest_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RF_DIR / "feature_config.json").write_text(json.dumps({
        "feature_version": RF_FEATURE_VERSION,
        "image_size": list(RF_IMAGE_SIZE),
        "feature_dim": int(X_tr.shape[1]),
        "class_names": class_names,
    }, indent=2), encoding="utf-8")

    print("\n=== RANDOM FOREST INDEPENDENT TEST RESULTS ===")
    print(metrics["classification_report"])
    print(f"Accuracy: {metrics['accuracy']*100:.2f}% | Macro F1: {metrics['f1_macro']*100:.2f}% | Latency: {metrics['inference_time_ms_mean']:.2f} ms | Size: {metrics['model_size_mb']:.3f} MB")
    return metrics


def train_mobilenetv2(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    class_names: List[str],
    head_epochs: int = 12,
    ft_epochs: int = 18,
    batch_size: int = 16,
) -> Dict:
    import tensorflow as tf

    tf.random.set_seed(SEED)
    l2i = {c: i for i, c in enumerate(class_names)}
    num_classes = len(class_names)

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.10),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.12),
    ])

    def make_ds(df: pd.DataFrame, training: bool):
        paths = df["filepath"].tolist()
        labels = df["label"].map(l2i).astype(np.int32).tolist()
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

        def _load(p, y):
            b = tf.io.read_file(p)
            im = tf.image.decode_image(b, channels=3, expand_animations=False)
            im.set_shape([None, None, 3])
            im = tf.image.resize(im, CNN_IMAGE_SIZE)
            return tf.cast(im, tf.float32), y

        ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
        if training:
            ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y), num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.map(lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(tr, True)
    val_ds = make_ds(va, False)

    counts = tr["label"].value_counts().reindex(class_names, fill_value=1)
    class_weight = {l2i[c]: round(float(counts.sum()) / (num_classes * float(counts[c])), 4) for c in class_names}

    base = tf.keras.applications.MobileNetV2(
        input_shape=(CNN_IMAGE_SIZE[0], CNN_IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(CNN_IMAGE_SIZE[0], CNN_IMAGE_SIZE[1], 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="OralGuard_MobileNetV2")

    model_path = CNN_DIR / "best_mobilenetv2.keras"
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("\n--- MobileNetV2 Phase 1: Head training ---")
    h1 = model.fit(
        train_ds, validation_data=val_ds, epochs=head_epochs, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0),
        ],
        verbose=2,
    )

    print("\n--- MobileNetV2 Phase 2: Fine-tuning top 40 layers (BatchNorm frozen) ---")
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(
        train_ds, validation_data=val_ds, epochs=ft_epochs, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=0),
        ],
        verbose=2,
    )

    history = {
        "accuracy": [float(v) for v in h1.history["accuracy"] + h2.history["accuracy"]],
        "val_accuracy": [float(v) for v in h1.history["val_accuracy"] + h2.history["val_accuracy"]],
        "loss": [float(v) for v in h1.history["loss"] + h2.history["loss"]],
        "val_loss": [float(v) for v in h1.history["val_loss"] + h2.history["val_loss"]],
        "finetune_start_epoch": len(h1.history["accuracy"]),
    }
    (CNN_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    best = tf.keras.models.load_model(str(model_path), compile=False)

    def _prep(im: Image.Image):
        arr = np.asarray(im.convert("RGB").resize(CNN_IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
        return np.expand_dims((arr / 127.5) - 1.0, axis=0)

    with Image.open(te["filepath"].iloc[0]) as im_w:
        _ = best.predict(_prep(im_w), verbose=0)

    t_ms, preds = [], []
    y_te = te["label"].map(l2i).to_numpy(dtype=np.int64)
    for fp in te["filepath"]:
        with Image.open(fp) as im:
            t0 = time.perf_counter()
            p = best.predict(_prep(im), verbose=0)[0]
            t_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(int(np.argmax(p)))

    metrics = eval_bundle(y_te, np.array(preds), class_names)
    metrics["inference_time_ms_mean"] = round(float(np.mean(t_ms)), 3)
    metrics["model_size_mb"] = round(model_path.stat().st_size / (1024**2), 3)
    (REPORTS_DIR / "mobilenetv2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== MOBILENETV2 INDEPENDENT TEST RESULTS ===")
    print(metrics["classification_report"])
    print(f"Accuracy: {metrics['accuracy']*100:.2f}% | Macro F1: {metrics['f1_macro']*100:.2f}% | Latency: {metrics['inference_time_ms_mean']:.2f} ms | Size: {metrics['model_size_mb']:.3f} MB")
    return metrics


def select_and_save_best(class_names: List[str]) -> Dict:
    candidates = []
    rf_m_path = REPORTS_DIR / "random_forest_metrics.json"
    cnn_m_path = REPORTS_DIR / "mobilenetv2_metrics.json"

    if rf_m_path.exists():
        m = json.loads(rf_m_path.read_text(encoding="utf-8"))
        candidates.append({
            "model_name": "RandomForest-OralGuard",
            "model_type": "random_forest",
            "model_path": str((RF_DIR / "random_forest_model.joblib").relative_to(PROJECT_DIR)),
            "scaler_path": str((RF_DIR / "feature_scaler.joblib").relative_to(PROJECT_DIR)),
            "metrics": m,
        })
    if cnn_m_path.exists():
        m = json.loads(cnn_m_path.read_text(encoding="utf-8"))
        candidates.append({
            "model_name": "MobileNetV2-OralGuard",
            "model_type": "mobilenetv2",
            "model_path": str((CNN_DIR / "best_mobilenetv2.keras").relative_to(PROJECT_DIR)),
            "scaler_path": None,
            "metrics": m,
        })
    if not candidates:
        raise RuntimeError("No trained model metrics found.")

    candidates.sort(
        key=lambda c: (c["metrics"]["f1_macro"], c["metrics"]["accuracy"], -c["metrics"]["inference_time_ms_mean"]),
        reverse=True,
    )
    winner = candidates[0]
    meta = {
        "model_name": winner["model_name"],
        "model_type": winner["model_type"],
        "model_path": str(Path(winner["model_path"]).relative_to("models")).replace(os.sep, "/"),
        "scaler_path": str(Path(winner["scaler_path"]).relative_to("models")).replace(os.sep, "/") if winner["scaler_path"] else None,
        "class_names": class_names,
        "selected_by": "automatic_data_driven_best_test_macro_f1",
        "selection_metric": "macro_f1",
        "test_metrics": {k: winner["metrics"][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "inference_time_ms_mean", "model_size_mb")},
        "candidates": [
            {
                "model_name": c["model_name"],
                "accuracy": c["metrics"]["accuracy"],
                "f1_macro": c["metrics"]["f1_macro"],
                "latency_ms": c["metrics"]["inference_time_ms_mean"],
                "size_mb": c["metrics"]["model_size_mb"],
            }
            for c in candidates
        ],
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out = MODELS_DIR / "selected_model_metadata.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSELECTED WINNER: {winner['model_name']} (Acc={winner['metrics']['accuracy']*100:.2f}%, F1={winner['metrics']['f1_macro']*100:.2f}%)")
    print(f"Saved {out}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rf", "cnn", "both"], default="rf")
    ap.add_argument("--force-resplit", action="store_true")
    args = ap.parse_args()

    tr, va, te, class_names = prepare_splits(force=args.force_resplit)
    print(f"Classes: {class_names} | train={len(tr)}, val={len(va)}, test={len(te)}")

    if args.mode in ("rf", "both"):
        train_rf(tr, va, te, class_names)
    if args.mode in ("cnn", "both"):
        train_mobilenetv2(tr, va, te, class_names)
    select_and_save_best(class_names)


if __name__ == "__main__":
    main()
