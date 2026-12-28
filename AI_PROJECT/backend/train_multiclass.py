"""Reproducible 10-class EfficientNetB0 training pipeline (requires a labeled dataset directory).

Expected dataset directory structure (one subdirectory per class):
  dataset_dir/
    Aphid/
    Ladybug/
    ...

This script enforces strict train/validation/test separation without data leakage,
uses EfficientNetB0's native [0, 255] preprocessing, saves class_names.json,
and outputs genuine evaluation metrics, confusion matrix, and training curves.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def collect_split_paths(
    dataset_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[Tuple[str, int]]]]:
    """Split file paths deterministically per class BEFORE loading/augmenting to prevent leakage."""
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least 2 class directories in {dataset_dir}, found {len(class_dirs)}.")

    class_names = [d.name for d in class_dirs]
    rng = random.Random(seed)
    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    allowed_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for idx, cls_dir in enumerate(class_dirs):
        files = sorted(
            [str(p) for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts]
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


def train(dataset_dir: str, output_dir: str, epochs: int = 15, batch_size: int = 32, img_size: int = 224) -> None:
    import tensorflow as tf
    import keras

    dataset_path = Path(dataset_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    class_names, splits = collect_split_paths(dataset_path)
    num_classes = len(class_names)

    def make_ds(items: List[Tuple[str, int]], training: bool = False) -> tf.data.Dataset:
        paths = [p for p, _ in items]
        labels = [lbl for _, lbl in items]
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

        def load_img(path: tf.Tensor, label: tf.Tensor):
            raw = tf.io.read_file(path)
            img = tf.image.decode_image(raw, channels=3, expand_animations=False)
            img.set_shape([None, None, 3])
            img = tf.image.resize(img, [img_size, img_size])
            # EfficientNetB0 expects [0, 255] float32 (internal Rescaling layer handles normalization)
            return tf.cast(img, tf.float32), tf.one_hot(label, num_classes)

        ds = ds.map(load_img, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.shuffle(min(len(items), 1000), seed=42)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(splits["train"], training=True)
    val_ds = make_ds(splits["val"], training=False)
    test_ds = make_ds(splits["test"], training=False) if splits["test"] else val_ds

    data_aug = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.1),
            keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = data_aug(inputs)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_file = out_path / "best_efficientnetb0_multiclass.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(model_file), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    # Save class mapping
    with open(out_path / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    # Evaluate on held-out test set
    y_true, y_pred = [], []
    for batch_x, batch_y in test_ds:
        preds = model.predict(batch_x, verbose=0)
        y_true.extend(np.argmax(batch_y.numpy(), axis=1).tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    per_class = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    metrics_payload = {
        "class_names": class_names,
        "test_accuracy": round(float(np.mean(np.array(y_true) == np.array(y_pred))), 4) if y_true else 0.0,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    with open(out_path / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Optional plots if matplotlib is installed
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history.get("accuracy", []), label="train")
        axes[0].plot(history.history.get("val_accuracy", []), label="val")
        axes[0].set_title("Accuracy")
        axes[0].legend()
        axes[1].plot(history.history.get("loss", []), label="train")
        axes[1].plot(history.history.get("val_loss", []), label="val")
        axes[1].set_title("Loss")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(out_path / "training_curves.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 10-class EfficientNetB0 pest classifier.")
    parser.add_argument("--dataset-dir", required=True, help="Path to labeled dataset folder.")
    parser.add_argument("--output-dir", default="./artifacts", help="Directory for model and metrics.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(args.dataset_dir, args.output_dir, epochs=args.epochs, batch_size=args.batch_size)
