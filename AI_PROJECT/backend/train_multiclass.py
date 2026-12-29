"""Reproducible 10-class EfficientNetB0 two-stage transfer learning pipeline.

Supports pre-split dataset directories:
  dataset_dir/
    train/<ClassName>/
    valid/<ClassName>/   (or val/<ClassName>/)
    test/<ClassName>/

Also supports unsplit flat class directories (splitting deterministically 70/15/15).
Enforces strict train/validation/test separation, uses EfficientNetB0's native
[0, 255] float32 preprocessing, computes training class weights, runs two-stage
training (Stage 1 frozen feature extraction, Stage 2 fine-tuning with frozen
BatchNormalization), evaluates the held-out test set exactly once, and saves
class_names.json, training history, confusion matrix, classification report,
misclassified samples, and training/evaluation plots.
"""

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_presplit_paths(
    dataset_dir: Path,
) -> Tuple[List[str], Dict[str, List[Tuple[str, int]]]]:
    """Load pre-split train / valid(or val) / test directories without modifying splits."""
    train_dir = dataset_dir / "train"
    valid_dir = dataset_dir / "valid" if (dataset_dir / "valid").is_dir() else dataset_dir / "val"
    test_dir = dataset_dir / "test"

    if not (train_dir.is_dir() and valid_dir.is_dir() and test_dir.is_dir()):
        raise ValueError(f"Expected train/, valid/(or val/), and test/ inside {dataset_dir}")

    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    if len(class_names) < 2:
        raise ValueError(f"Expected at least 2 classes in {train_dir}, found {len(class_names)}.")

    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    split_dirs = {"train": train_dir, "val": valid_dir, "test": test_dir}

    for sp_key, sp_path in split_dirs.items():
        sp_classes = sorted([d.name for d in sp_path.iterdir() if d.is_dir()])
        if sp_classes != class_names:
            raise ValueError(f"Class mismatch in {sp_path}: expected {class_names}, got {sp_classes}")
        for idx, cls_name in enumerate(class_names):
            cls_dir = sp_path / cls_name
            files = sorted(
                [str(p) for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS]
            )
            if not files:
                raise ValueError(f"Split '{sp_key}' class '{cls_name}' has 0 supported images.")
            splits[sp_key].extend((f, idx) for f in files)

    return class_names, splits


def collect_split_paths(
    dataset_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[Tuple[str, int]]]]:
    """Load pre-split dirs if present, else deterministically split flat class dirs."""
    if (dataset_dir / "train").is_dir() and (
        (dataset_dir / "valid").is_dir() or (dataset_dir / "val").is_dir()
    ) and (dataset_dir / "test").is_dir():
        return collect_presplit_paths(dataset_dir)

    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least 2 class directories in {dataset_dir}, found {len(class_dirs)}.")

    class_names = [d.name for d in class_dirs]
    rng = random.Random(seed)
    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}

    for idx, cls_dir in enumerate(class_dirs):
        files = sorted(
            [str(p) for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS]
        )
        if not files:
            raise ValueError(f"Class directory '{cls_dir.name}' contains no supported image files.")
        rng.shuffle(files)
        n = len(files)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        splits["train"].extend((f, idx) for f in files[:n_train])
        splits["val"].extend((f, idx) for f in files[n_train : n_train + n_val])
        splits["test"].extend((f, idx) for f in files[n_train + n_val :])

    for key in splits:
        rng.shuffle(splits[key])
    return class_names, splits


def compute_class_weights(train_items: List[Tuple[str, int]], num_classes: int) -> Dict[int, float]:
    """Compute balanced class weights from training label frequencies."""
    counts = Counter(lbl for _, lbl in train_items)
    total = len(train_items)
    return {
        idx: round(total / (num_classes * counts[idx]), 6)
        for idx in range(num_classes)
    }


def train(
    dataset_dir: str,
    output_dir: str,
    model_output: Optional[str] = None,
    stage1_epochs: int = 10,
    stage2_epochs: int = 8,
    batch_size: int = 32,
    img_size: int = 224,
    unfreeze_layers: int = 25,
    seed: int = 42,
) -> Dict[str, object]:
    import tensorflow as tf
    import keras

    # Compatibility shim for Keras 3.16 + NumPy 1.24 (NumPy 1.x rejects copy=None)
    def _compat_var_array(self, dtype=None, *, copy=None):
        arr = np.asarray(self.value.__array__(), dtype=dtype)
        return arr.copy() if copy else arr

    keras.Variable.__array__ = _compat_var_array

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    dataset_path = Path(dataset_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stage1_ckpt = out_path / "stage1_best.keras"
    final_model_path = Path(model_output) if model_output else (out_path / "best_efficientnetb0_multiclass_candidate.keras")
    final_model_path.parent.mkdir(parents=True, exist_ok=True)

    class_names, splits = collect_split_paths(dataset_path, seed=seed)
    num_classes = len(class_names)
    class_weights = compute_class_weights(splits["train"], num_classes)

    # Save class mapping immediately
    with open(out_path / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    def make_ds(items: List[Tuple[str, int]], training: bool = False) -> tf.data.Dataset:
        paths = [p for p, _ in items]
        labels = [lbl for _, lbl in items]
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(min(len(items), 2000), seed=seed, reshuffle_each_iteration=True)

        def load_img(path: tf.Tensor, label: tf.Tensor):
            raw = tf.io.read_file(path)
            img = tf.image.decode_image(raw, channels=3, expand_animations=False)
            img.set_shape([None, None, 3])
            img = tf.image.resize(img, [img_size, img_size])
            # EfficientNetB0 expects [0, 255] float32 (internal Rescaling + Normalization)
            return tf.cast(img, tf.float32), tf.cast(label, tf.int32)

        ds = ds.map(load_img, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(1)

    train_ds = make_ds(splits["train"], training=True)
    val_ds = make_ds(splits["val"], training=False)
    test_ds = make_ds(splits["test"], training=False)

    # --- Stage 1: Feature Extraction (Frozen Backbone) ---
    data_aug = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.1),
            keras.layers.RandomZoom(0.1),
            keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
        name="efficientnetb0",
    )
    base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_image")
    x = data_aug(inputs)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = keras.layers.Dropout(0.3, name="head_dropout")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = keras.Model(inputs, outputs, name="agripest_efficientnetb0_10class")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    t0 = time.time()
    print(f"=== STAGE 1 START (epochs={stage1_epochs}, batch_size={batch_size}, train={len(splits['train'])}, val={len(splits['val'])}) ===", flush=True)
    s1_callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(stage1_ckpt), monitor="val_loss", mode="min", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
    ]
    s1_hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=class_weights,
        callbacks=s1_callbacks,
        verbose=1,
    )
    s1_duration = round(time.time() - t0, 2)

    # --- Stage 2: Fine-tuning top layers (BatchNorm remains frozen) ---
    print(f"=== STAGE 2 START (loading {stage1_ckpt}, unfreezing top {unfreeze_layers} backbone layers with BatchNorm frozen) ===", flush=True)
    model = keras.models.load_model(str(stage1_ckpt))
    backbone = model.get_layer("efficientnetb0")
    backbone.trainable = True
    total_backbone_layers = len(backbone.layers)
    freeze_until = max(0, total_backbone_layers - unfreeze_layers)
    unfrozen_non_bn = 0
    frozen_bn = 0
    for idx, layer in enumerate(backbone.layers):
        if idx < freeze_until:
            layer.trainable = False
        elif isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
            frozen_bn += 1
        else:
            layer.trainable = True
            unfrozen_non_bn += 1

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    t1 = time.time()
    s2_callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(final_model_path), monitor="val_loss", mode="min", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
    ]
    s2_hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        class_weight=class_weights,
        callbacks=s2_callbacks,
        verbose=1,
    )
    s2_duration = round(time.time() - t1, 2)
    total_duration = round(time.time() - t0, 2)

    # Fallback if Stage 2 never improved over Stage 1
    if not final_model_path.exists():
        model.save(str(final_model_path))

    # --- Combine & save training history ---
    combined_rows = []
    for ep_i in range(len(s1_hist.history.get("loss", []))):
        combined_rows.append({
            "stage": 1,
            "epoch_in_stage": ep_i + 1,
            "global_epoch": len(combined_rows) + 1,
            "loss": float(s1_hist.history["loss"][ep_i]),
            "accuracy": float(s1_hist.history["accuracy"][ep_i]),
            "val_loss": float(s1_hist.history["val_loss"][ep_i]),
            "val_accuracy": float(s1_hist.history["val_accuracy"][ep_i]),
        })
    for ep_i in range(len(s2_hist.history.get("loss", []))):
        combined_rows.append({
            "stage": 2,
            "epoch_in_stage": ep_i + 1,
            "global_epoch": len(combined_rows) + 1,
            "loss": float(s2_hist.history["loss"][ep_i]),
            "accuracy": float(s2_hist.history["accuracy"][ep_i]),
            "val_loss": float(s2_hist.history["val_loss"][ep_i]),
            "val_accuracy": float(s2_hist.history["val_accuracy"][ep_i]),
        })

    with open(out_path / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(combined_rows, f, indent=2)
    with open(out_path / "training_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "epoch_in_stage", "global_epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
        w.writeheader()
        w.writerows(combined_rows)

    # --- Single Held-Out Test Evaluation ---
    print(f"=== EVALUATING FINAL MODEL ON HELD-OUT TEST SET ({len(splits['test'])} images) ===", flush=True)
    best_model = keras.models.load_model(str(final_model_path))
    test_probs = best_model.predict(test_ds, verbose=0)
    y_true = np.array([lbl for _, lbl in splits["test"]], dtype=int)
    y_pred = np.argmax(test_probs, axis=1)
    y_conf = np.max(test_probs, axis=1)

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    per_class = {}
    precs, recs, f1s, supports = [], [], [], []
    report_lines = [f"{'Class':<15} {'Precision':>9} {'Recall':>9} {'F1-Score':>9} {'Support':>9}"]
    report_lines.append("-" * 55)
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        sup = int(np.sum(cm[i, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        supports.append(sup)
        report_lines.append(f"{name:<15} {prec:>9.4f} {rec:>9.4f} {f1:>9.4f} {sup:>9d}")

    test_acc = float(np.mean(y_true == y_pred))
    macro_p = float(np.mean(precs))
    macro_r = float(np.mean(recs))
    macro_f1 = float(np.mean(f1s))
    total_sup = sum(supports)
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_sup) if total_sup else 0.0
    report_lines.append("-" * 55)
    report_lines.append(f"{'Accuracy':<15} {'':>9} {'':>9} {test_acc:>9.4f} {total_sup:>9d}")
    report_lines.append(f"{'Macro Avg':<15} {macro_p:>9.4f} {macro_r:>9.4f} {macro_f1:>9.4f} {total_sup:>9d}")
    report_lines.append(f"{'Weighted Avg':<15} {'':>9} {'':>9} {weighted_f1:>9.4f} {total_sup:>9d}")

    (out_path / "classification_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Save misclassified test samples
    misclassified = []
    for idx, (path_str, true_lbl) in enumerate(splits["test"]):
        pred_lbl = int(y_pred[idx])
        if pred_lbl != int(true_lbl):
            misclassified.append({
                "path": path_str,
                "true_class": class_names[int(true_lbl)],
                "predicted_class": class_names[pred_lbl],
                "predicted_confidence": round(float(y_conf[idx]), 4),
                "true_class_prob": round(float(test_probs[idx, int(true_lbl)]), 4),
            })
    with open(out_path / "misclassified_samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["path", "true_class", "predicted_class", "predicted_confidence", "true_class_prob"],
        )
        w.writeheader()
        w.writerows(misclassified)

    s1_best_val_loss = float(min(s1_hist.history["val_loss"]))
    s1_best_val_acc = float(max(s1_hist.history["val_accuracy"]))
    s2_best_val_loss = float(min(s2_hist.history["val_loss"]))
    s2_best_val_acc = float(max(s2_hist.history["val_accuracy"]))

    model_config = {
        "architecture": "EfficientNetB0",
        "weights": "imagenet",
        "input_shape": [img_size, img_size, 3],
        "preprocessing": "native EfficientNetB0 [0, 255] float32",
        "num_classes": num_classes,
        "class_names": class_names,
        "loss": "sparse_categorical_crossentropy",
        "batch_size": batch_size,
        "seed": seed,
        "stage1": {"epochs_requested": stage1_epochs, "epochs_ran": len(s1_hist.history["loss"]), "optimizer": "Adam", "lr": 1e-3, "backbone_trainable": False},
        "stage2": {"epochs_requested": stage2_epochs, "epochs_ran": len(s2_hist.history["loss"]), "optimizer": "Adam", "lr": 1e-5, "unfreeze_top_layers": unfreeze_layers, "unfrozen_non_bn": unfrozen_non_bn, "frozen_bn": frozen_bn},
        "class_weights": {class_names[k]: v for k, v in class_weights.items()},
        "split_counts": {k: len(v) for k, v in splits.items()},
        "dataset_limitations": [
            "Aphid test has only 5 independent source photographs.",
            "Ant test has only 15 independent source photographs.",
            "Moth is entirely GBIF-sourced.",
            "Beetle and Spider have mixed Specifly + GBIF sources.",
        ],
        "candidate_model_path": str(final_model_path),
    }
    (out_path / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    metrics_payload = {
        "class_names": class_names,
        "stage1_best_val_loss": round(s1_best_val_loss, 4),
        "stage1_best_val_accuracy": round(s1_best_val_acc, 4),
        "stage2_best_val_loss": round(s2_best_val_loss, 4),
        "stage2_best_val_accuracy": round(s2_best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "misclassified_count": len(misclassified),
        "test_total": int(total_sup),
        "duration_seconds": {"stage1": s1_duration, "stage2": s2_duration, "total": total_duration},
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }
    (out_path / "evaluation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # --- Plots ---
    try:
        import matplotlib.pyplot as plt

        epochs_x = [r["global_epoch"] for r in combined_rows]
        s1_len = len(s1_hist.history["loss"])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(epochs_x, [r["accuracy"] for r in combined_rows], label="train_acc")
        axes[0].plot(epochs_x, [r["val_accuracy"] for r in combined_rows], label="val_acc")
        axes[0].axvline(x=s1_len + 0.5, color="gray", linestyle="--", label="Stage 2 start")
        axes[0].set_title("Training & Validation Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()

        axes[1].plot(epochs_x, [r["loss"] for r in combined_rows], label="train_loss")
        axes[1].plot(epochs_x, [r["val_loss"] for r in combined_rows], label="val_loss")
        axes[1].axvline(x=s1_len + 0.5, color="gray", linestyle="--", label="Stage 2 start")
        axes[1].set_title("Training & Validation Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Sparse Categorical Crossentropy")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(out_path / "training_curves.png", dpi=150)
        plt.close(fig)

        fig_cm, ax_cm = plt.subplots(figsize=(9, 8))
        im = ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
        fig_cm.colorbar(im, ax=ax_cm)
        ax_cm.set(
            xticks=np.arange(num_classes),
            yticks=np.arange(num_classes),
            xticklabels=class_names,
            yticklabels=class_names,
            title="Test Set Confusion Matrix (10-Class EfficientNetB0 Candidate)",
            ylabel="True Class",
            xlabel="Predicted Class",
        )
        plt.setp(ax_cm.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        thresh = cm.max() / 2.0
        for i in range(num_classes):
            for j in range(num_classes):
                ax_cm.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )
        fig_cm.tight_layout()
        fig_cm.savefig(out_path / "confusion_matrix.png", dpi=150)
        plt.close(fig_cm)
    except ImportError:
        pass

    print("TRAINING_AND_EVALUATION_COMPLETE", json.dumps(metrics_payload, indent=2), flush=True)
    return metrics_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 10-class EfficientNetB0 pest classifier.")
    parser.add_argument("--dataset-dir", required=True, help="Path to labeled dataset folder.")
    parser.add_argument("--output-dir", default="./artifacts", help="Directory for logs and metrics.")
    parser.add_argument("--model-output", default=None, help="Path for final saved .keras model.")
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--unfreeze-layers", type=int, default=25)
    args = parser.parse_args()
    train(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        model_output=args.model_output,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        unfreeze_layers=args.unfreeze_layers,
    )
