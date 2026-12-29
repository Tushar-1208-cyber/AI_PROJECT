"""Machine Learning pipeline utilities: image validation, preprocessing, model capability inspection, and Grad-CAM."""

import base64
import binascii
import io
import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Decompression-bomb guard (max ~25 megapixels)
Image.MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF"}


class ImageValidationError(ValueError):
    """Raised when an uploaded or base64 image fails validation."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def decode_base64_image(raw_value: str) -> bytes:
    """Validate and decode a base64 image string (with optional data URL prefix)."""
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ImageValidationError("Image data must be a non-empty base64 string.", 400)

    payload = raw_value.strip()
    if payload.startswith("data:"):
        if "," not in payload:
            raise ImageValidationError("Malformed data URL image payload.", 400)
        header, payload = payload.split(",", 1)
        if not header.lower().startswith("data:image/"):
            raise ImageValidationError("Unsupported data URL MIME type. Expected an image.", 415)

    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError(f"Invalid base64 image encoding: {exc}", 400) from exc

    if not decoded:
        raise ImageValidationError("Decoded image payload is empty.", 400)
    return decoded


def validate_and_load_image(image_bytes: bytes) -> Image.Image:
    """Verify image integrity with Pillow, apply EXIF orientation, and convert safely to RGB."""
    if not image_bytes:
        raise ImageValidationError("Empty image file.", 400)

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{img_format or 'unknown'}'. Allowed: JPEG, PNG, WEBP, BMP, GIF.",
                    415,
                )
            probe.verify()

        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[3])
                return background
            return img.convert("RGB")
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image exceeds maximum allowed pixel dimensions.", 413) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("Invalid or corrupted image file.", 400) from exc


def load_class_names(mapping_path: str, expected_classes: Optional[List[str]] = None) -> List[str]:
    """Load and validate class-index mapping from JSON."""
    if not mapping_path or not os.path.isfile(mapping_path):
        if expected_classes:
            return sorted(expected_classes)
        raise FileNotFoundError(f"Class mapping file not found: {mapping_path}")

    with open(mapping_path, "r", encoding="utf-8") as fh:
        loaded = json.load(fh)

    if not isinstance(loaded, list) or not all(isinstance(c, str) and c.strip() for c in loaded):
        raise ValueError("class_names.json must be a JSON array of non-empty class name strings.")

    cleaned = [c.strip() for c in loaded]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("class_names.json contains duplicate class names.")

    if expected_classes is not None:
        if len(cleaned) != len(expected_classes) or set(cleaned) != set(expected_classes):
            raise ValueError(
                f"class_names.json classes {cleaned} do not match expected metadata classes {expected_classes}."
            )
    return cleaned


def _iter_layers_recursive(model: Any, parent_name: Optional[str] = None) -> Iterable[Tuple[Any, Optional[str]]]:
    """Yield (layer, parent_layer_name) across top-level and nested Keras sub-models safely."""
    layers = getattr(model, "layers", None)
    if not isinstance(layers, (list, tuple)):
        return
    for layer in layers:
        yield layer, parent_name
        sublayers = getattr(layer, "layers", None)
        if isinstance(sublayers, (list, tuple)) and sublayers:
            yield from _iter_layers_recursive(layer, parent_name=getattr(layer, "name", parent_name))


def inspect_model_capabilities(model: Any, expected_classes: List[str]) -> Dict[str, Any]:
    """Inspect loaded Keras model architecture to verify input/output shapes and internal preprocessing."""
    input_shape = tuple(model.input_shape) if getattr(model, "input_shape", None) else None
    output_shape = tuple(model.output_shape) if getattr(model, "output_shape", None) else None

    target_h = int(input_shape[1]) if input_shape and len(input_shape) >= 3 and input_shape[1] else 224
    target_w = int(input_shape[2]) if input_shape and len(input_shape) >= 3 and input_shape[2] else 224
    output_units = int(output_shape[-1]) if output_shape and output_shape[-1] is not None else None

    last_layer = model.layers[-1] if getattr(model, "layers", None) else None
    last_cfg = last_layer.get_config() if last_layer else {}
    last_activation = str(last_cfg.get("activation", "unknown"))

    # Check if model (or a nested backbone such as EfficientNetB0) already contains Rescaling
    has_internal_rescaling = False
    last_conv_layer_name: Optional[str] = None
    last_conv_parent_name: Optional[str] = None
    for layer, parent_name in _iter_layers_recursive(model):
        cls_name = type(layer).__name__
        if cls_name == "Rescaling":
            has_internal_rescaling = True
        if "Conv2D" in cls_name or getattr(layer, "name", None) == "top_activation":
            last_conv_layer_name = layer.name
            last_conv_parent_name = parent_name

    is_binary = output_units == 1
    multiclass_ready = (output_units == len(expected_classes)) and (not is_binary)

    mismatch_reason = None
    if is_binary:
        mismatch_reason = (
            f"Loaded model has a single binary output (shape={output_shape}, activation={last_activation}), "
            f"not a {len(expected_classes)}-class softmax head. Mapping binary output to 10 insect classes is disabled."
        )
    elif output_units != len(expected_classes):
        mismatch_reason = (
            f"Loaded model output units ({output_units}) do not match configured class count ({len(expected_classes)})."
        )

    return {
        "input_shape": list(input_shape) if input_shape else None,
        "output_shape": list(output_shape) if output_shape else None,
        "target_size": (target_w, target_h),
        "output_units": output_units,
        "last_activation": last_activation,
        "has_internal_rescaling": has_internal_rescaling,
        "last_conv_layer": last_conv_layer_name,
        "last_conv_parent": last_conv_parent_name,
        "is_binary_model": is_binary,
        "multiclass_ready": multiclass_ready,
        "mismatch_reason": mismatch_reason,
    }


def preprocess_image(
    image: Image.Image,
    target_size: Tuple[int, int] = (224, 224),
    has_internal_rescaling: bool = True,
) -> np.ndarray:
    """Resize RGB image consistently with model's expected input range."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    resized = image.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype="float32")
    if not has_internal_rescaling:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def compute_uncertainty_flags(probs: np.ndarray, confidence_threshold: float = 0.60) -> Dict[str, Any]:
    """Compute confidence & normalized entropy to flag uncertain or out-of-distribution inputs."""
    clipped = np.clip(probs, 1e-7, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    max_entropy = float(np.log(len(probs))) if len(probs) > 1 else 1.0
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    top_conf = float(np.max(probs))
    is_uncertain = (top_conf < confidence_threshold) or (norm_entropy > 0.75)
    return {
        "is_uncertain": is_uncertain,
        "normalized_entropy": round(norm_entropy, 4),
        "confidence_threshold": confidence_threshold,
    }


def predict_multiclass(
    model: Any,
    image: Image.Image,
    capabilities: Dict[str, Any],
    class_names: List[str],
    confidence_threshold: float = 0.60,
) -> Dict[str, Any]:
    """Run validated inference for a verified multiclass model."""
    if not capabilities.get("multiclass_ready"):
        raise RuntimeError(capabilities.get("mismatch_reason") or "Model is not multiclass-ready.")

    batch = preprocess_image(
        image,
        target_size=tuple(capabilities["target_size"]),
        has_internal_rescaling=bool(capabilities["has_internal_rescaling"]),
    )
    preds = model.predict(batch, verbose=0)
    if preds is None or preds.ndim != 2 or preds.shape[1] != len(class_names):
        raise ValueError(f"Unexpected prediction shape: {getattr(preds, 'shape', None)}")

    probs = preds[0].astype("float64")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model returned non-finite prediction values.")

    # Normalize if model outputs logits instead of probabilities
    prob_sum = float(np.sum(probs))
    if not (0.98 <= prob_sum <= 1.02) or np.any(probs < 0):
        exp = np.exp(probs - np.max(probs))
        probs = exp / np.sum(exp)

    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    top_indices = np.argsort(probs)[-3:][::-1]
    top_predictions = [
        {"class": class_names[int(idx)], "confidence": round(float(probs[int(idx)]), 6)}
        for idx in top_indices
    ]

    uncertainty = compute_uncertainty_flags(probs, confidence_threshold=confidence_threshold)

    return {
        "predicted_class": "Unknown / Uncertain" if uncertainty["is_uncertain"] else class_names[top_idx],
        "raw_top_class": class_names[top_idx],
        "confidence": round(top_conf, 6),
        "top_predictions": top_predictions,
        "all_predictions": {class_names[i]: round(float(probs[i]), 6) for i in range(len(class_names))},
        **uncertainty,
    }


def generate_gradcam_overlay_base64(
    model: Any,
    image: Image.Image,
    capabilities: Dict[str, Any],
    class_index: int,
) -> Optional[str]:
    """Generate a Grad-CAM heatmap overlay as base64 PNG for a verified multiclass model."""
    conv_layer_name = capabilities.get("last_conv_layer")
    if not capabilities.get("multiclass_ready") or not conv_layer_name:
        return None

    try:
        import tensorflow as tf

        target_size = tuple(capabilities["target_size"])
        batch = preprocess_image(
            image,
            target_size=target_size,
            has_internal_rescaling=bool(capabilities["has_internal_rescaling"]),
        )
        parent_name = capabilities.get("last_conv_parent")
        if parent_name:
            backbone = model.get_layer(parent_name)
            grad_backbone = tf.keras.models.Model(
                inputs=backbone.inputs,
                outputs=[backbone.get_layer(conv_layer_name).output, backbone.output],
            )
            backbone_idx = next(
                (i for i, lyr in enumerate(model.layers) if lyr.name == parent_name),
                None,
            )
            if backbone_idx is None:
                return None
            head_layers = model.layers[backbone_idx + 1 :]

            with tf.GradientTape() as tape:
                x_in = tf.cast(batch, tf.float32)
                conv_outputs, x_feat = grad_backbone(x_in, training=False)
                for head_lyr in head_layers:
                    x_feat = head_lyr(x_feat, training=False)
                loss = x_feat[:, class_index]
        else:
            grad_model = tf.keras.models.Model(
                inputs=model.inputs,
                outputs=[model.get_layer(conv_layer_name).output, model.output],
            )
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(tf.cast(batch, tf.float32))
                loss = predictions[:, class_index]

        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy()

        # Resize heatmap and blend with original image using simple RGB colormap
        heatmap_img = Image.fromarray(np.uint8(heatmap_np * 255)).resize(target_size, Image.Resampling.BILINEAR)
        heat_arr = np.asarray(heatmap_img, dtype="float32") / 255.0

        # Red-yellow-blue jet-like coloring without matplotlib dependency
        r = np.clip(1.5 - np.abs(4.0 * heat_arr - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * heat_arr - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * heat_arr - 1.0), 0.0, 1.0)
        color_map = np.stack([r, g, b], axis=-1) * 255.0

        orig_resized = np.asarray(image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR), dtype="float32")
        blended = np.clip(0.6 * orig_resized + 0.4 * color_map, 0, 255).astype("uint8")

        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:
        logger.warning("Grad-CAM generation skipped: %s", exc)
        return None
