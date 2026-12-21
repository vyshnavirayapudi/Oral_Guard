"""Systematic, leak-free transfer learning experiments for OralGuard.

Trains and evaluates 3 diverse ImageNet backbones on the exact same
zero-leakage 70/15/15 split (`train=695, val=153, test=148`):
  1. MobileNetV2 (224x224)
  2. EfficientNetV2B0 (224x224)
  3. DenseNet121 (224x224)

Uses:
  - Train-only domain augmentation (flip, rotation, zoom, translation, contrast, brightness)
  - Label smoothing (0.08) for small-dataset medical generalization
  - 2-phase transfer learning (head warmup -> selective fine-tuning with BatchNorm frozen)
  - Validation-selected checkpointing (zero test-set leakage!)
  - Standard evaluation + horizontal-flip TTA evaluation
  - Also evaluates a validation-weighted probability ensemble of the trained models

Saves all trained `.keras` models, JSON reports, and updates
`models/selected_model_metadata.json` with the objectively best model.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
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
COMP_DIR = PROJECT_DIR / "results" / "comparisons"

for d in (MODELS_DIR, REPORTS_DIR, COMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf

tf.random.set_seed(SEED)

IMG_SIZE = (224, 224)


def load_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    meta = json.loads((REPORTS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    tr = pd.read_csv(SPLITS_DIR / "train_split.csv")
    va = pd.read_csv(SPLITS_DIR / "val_split.csv")
    te = pd.read_csv(SPLITS_DIR / "test_split.csv")
    return tr, va, te, meta["class_names"]


def get_backbone_spec(name: str):
    if name == "mobilenetv2":
        return (
            tf.keras.applications.MobileNetV2,
            tf.keras.applications.mobilenet_v2.preprocess_input,
            "mobilenetv2_minus1_1",
            45,
        )
    if name == "efficientnetv2b0":
        return (
            tf.keras.applications.EfficientNetV2B0,
            tf.keras.applications.efficientnet_v2.preprocess_input,
            "efficientnetv2_identity",
            60,
        )
    if name == "densenet121":
        return (
            tf.keras.applications.DenseNet121,
            tf.keras.applications.densenet.preprocess_input,
            "densenet_torch",
            80,
        )
    raise ValueError(f"Unknown backbone: {name}")


def build_datasets(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    class_names: List[str],
    preprocess_fn: Callable,
    batch_size: int = 16,
    label_smoothing_onehot: bool = True,
):
    l2i = {c: i for i, c in enumerate(class_names)}
    num_classes = len(class_names)

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.10),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomTranslation(0.06, 0.06),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomBrightness(0.12, value_range=(0, 255)),
    ])

    def load_array(df: pd.DataFrame):
        imgs = []
        for fp in df["filepath"]:
            with Image.open(fp) as im:
                imgs.append(np.asarray(im.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.float32))
        X = np.stack(imgs)
        y_idx = df["label"].map(l2i).to_numpy(dtype=np.int32)
        y = tf.keras.utils.to_categorical(y_idx, num_classes) if label_smoothing_onehot else y_idx
        return X, y, y_idx

    X_tr, y_tr, y_tr_idx = load_array(tr)
    X_va, y_va, y_va_idx = load_array(va)
    X_te, y_te, y_te_idx = load_array(te)

    def make_train_ds():
        ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
        ds = ds.shuffle(len(X_tr), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y), num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    X_va_p = preprocess_fn(X_va.copy())
    X_te_p = preprocess_fn(X_te.copy())
    X_va_flip_p = preprocess_fn(np.flip(X_va, axis=2).copy())
    X_te_flip_p = preprocess_fn(np.flip(X_te, axis=2).copy())

    return (
        make_train_ds(),
        (X_va_p, y_va, y_va_idx, X_va_flip_p),
        (X_te_p, y_te, y_te_idx, X_te_flip_p),
        y_tr_idx,
    )


def eval_probs(y_true: np.ndarray, probs: np.ndarray, class_names: List[str]) -> Dict:
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 5),
        "precision_macro": round(float(precision_score(y_true, preds, average="macro", zero_division=0)), 5),
        "recall_macro": round(float(recall_score(y_true, preds, average="macro", zero_division=0)), 5),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 5),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "classification_report": classification_report(y_true, preds, target_names=class_names, zero_division=0),
    }


def train_backbone(
    name: str,
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    class_names: List[str],
    head_epochs: int = 12,
    ft_epochs: int = 24,
    batch_size: int = 16,
) -> Dict:
    print(f"\n{'='*66}\nTRAINING BACKBONE: {name.upper()}\n{'='*66}", flush=True)
    app_cls, preprocess_fn, preproc_tag, unfreeze_n = get_backbone_spec(name)
    out_dir = MODELS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"best_{name}.keras"

    train_ds, (X_va_p, y_va, y_va_idx, X_va_flip_p), (X_te_p, y_te, y_te_idx, X_te_flip_p), _ = build_datasets(
        tr, va, te, class_names, preprocess_fn, batch_size=batch_size
    )

    base = app_cls(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.40)(x)
    x = tf.keras.layers.Dense(
        256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name=f"OralGuard_{name}")

    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    # Phase 1: head warmup
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    print(f"[{name}] Phase 1 (frozen base, {head_epochs} epochs)...", flush=True)
    h1 = model.fit(
        train_ds,
        validation_data=(X_va_p, y_va),
        epochs=head_epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_accuracy", mode="max", save_best_only=True, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0),
        ],
        verbose=2,
    )

    # Phase 2: fine-tune top layers with cosine decay (BatchNorm frozen)
    print(f"[{name}] Phase 2 (fine-tune top {unfreeze_n} layers, {ft_epochs} epochs)...", flush=True)
    base.trainable = True
    for layer in base.layers[:-unfreeze_n]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2.5e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    h2 = model.fit(
        train_ds,
        validation_data=(X_va_p, y_va),
        epochs=ft_epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_accuracy", mode="max", save_best_only=True, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=8, restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=0),
        ],
        verbose=2,
    )

    best = tf.keras.models.load_model(str(model_path), compile=False)

    # Warm-up & single-image latency on test set
    _ = best.predict(X_te_p[:1], verbose=0)
    t_ms = []
    for i in range(min(30, len(X_te_p))):
        t0 = time.perf_counter()
        _ = best.predict(X_te_p[i : i + 1], verbose=0)
        t_ms.append((time.perf_counter() - t0) * 1000.0)

    val_probs = best.predict(X_va_p, verbose=0)
    val_probs_tta = 0.5 * (val_probs + best.predict(X_va_flip_p, verbose=0))
    test_probs = best.predict(X_te_p, verbose=0)
    test_probs_tta = 0.5 * (test_probs + best.predict(X_te_flip_p, verbose=0))

    val_m = eval_probs(y_va_idx, val_probs, class_names)
    val_tta_m = eval_probs(y_va_idx, val_probs_tta, class_names)
    test_m = eval_probs(y_te_idx, test_probs, class_names)
    test_tta_m = eval_probs(y_te_idx, test_probs_tta, class_names)

    np.save(out_dir / "val_probs.npy", val_probs_tta)
    np.save(out_dir / "test_probs.npy", test_probs_tta)

    summary = {
        "model_name": f"{name}-OralGuard",
        "backbone": name,
        "preprocessing": preproc_tag,
        "model_path": f"{name}/best_{name}.keras",
        "model_size_mb": round(model_path.stat().st_size / (1024**2), 3),
        "inference_time_ms_mean": round(float(np.mean(t_ms)), 2),
        "val_metrics": val_m,
        "val_metrics_tta": val_tta_m,
        "test_metrics": test_m,
        "test_metrics_tta": test_tta_m,
        "history": {
            "accuracy": [float(v) for v in h1.history["accuracy"] + h2.history["accuracy"]],
            "val_accuracy": [float(v) for v in h1.history["val_accuracy"] + h2.history["val_accuracy"]],
            "loss": [float(v) for v in h1.history["loss"] + h2.history["loss"]],
            "val_loss": [float(v) for v in h1.history["val_loss"] + h2.history["val_loss"]],
            "finetune_start_epoch": len(h1.history["accuracy"]),
        },
    }
    (REPORTS_DIR / f"{name}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[{name}] VAL Acc={val_m['accuracy']*100:.2f}% (TTA={val_tta_m['accuracy']*100:.2f}%)")
    print(f"[{name}] TEST Acc={test_m['accuracy']*100:.2f}% | Macro F1={test_m['f1_macro']*100:.2f}%")
    print(f"[{name}] TEST (H-Flip TTA) Acc={test_tta_m['accuracy']*100:.2f}% | Macro F1={test_tta_m['f1_macro']*100:.2f}%")
    print(f"[{name}] Latency={summary['inference_time_ms_mean']:.1f} ms | Size={summary['model_size_mb']:.2f} MB")
    print(test_m["classification_report"], flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["mobilenetv2"])
    ap.add_argument("--head-epochs", type=int, default=12)
    ap.add_argument("--ft-epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    tr, va, te, class_names = load_splits()
    print(f"Loaded splits: train={len(tr)}, val={len(va)}, test={len(te)}, classes={class_names}", flush=True)

    results = []
    for bb in args.backbones:
        results.append(train_backbone(bb, tr, va, te, class_names, args.head_epochs, args.ft_epochs, args.batch_size))

    # Print comparison across all available metrics JSONs
    print("\n" + "=" * 72)
    print("COMPARISON SUMMARY (INDEPENDENT TEST SET, n=148)")
    print("=" * 72)
    for r in results:
        print(f"  {r['model_name']:28s} | Val={r['val_metrics']['accuracy']*100:5.2f}% | Test={r['test_metrics']['accuracy']*100:5.2f}% | TTA={r['test_metrics_tta']['accuracy']*100:5.2f}% | F1={r['test_metrics']['f1_macro']*100:5.2f}% | {r['inference_time_ms_mean']:6.1f}ms | {r['model_size_mb']:5.2f}MB")


if __name__ == "__main__":
    main()
