# AgriPest Model Documentation

## Inspected Model Artifact (`AI_PROJECT/best_efficientnetb0.h5`)
- **Framework:** Keras `3.12.0` (`tensorflow` backend)
- **Architecture:** EfficientNetB0 backbone (`242` layers) + `GlobalAveragePooling2D` + `Dense(128, relu)` + `Dropout(0.3)` + `Dense(1, sigmoid)`
- **Input Shape:** `(None, 224, 224, 3)` (`float32`, raw `[0, 255]` RGB — internal `Rescaling(1/255)` + `Normalization` layers are embedded in the model)
- **Output Shape:** `(None, 1)` with `binary_crossentropy` training config

## Critical Limitation & Safeguard
- Because `best_efficientnetb0.h5` is a **binary** (`1`-unit sigmoid) model and no labeled 10-class dataset or training script exists in this repository, `ml_pipeline.inspect_model_capabilities()` marks `multiclass_ready = false` and refuses to map the single sigmoid output onto 10 insect classes.
- When a genuine 10-class dataset is available, run `AI_PROJECT/backend/train_multiclass.py`:
  ```bash
  python train_multiclass.py --dataset-dir /path/to/dataset --output-dir ./artifacts --epochs 15
  ```
- Training and inference both pass raw `[0, 255]` RGB `float32` tensors when internal `Rescaling` layers are present, preventing double `/255` normalization.
