"""Classifier interface and lazy CPU Keras loader (keeps CI TF-free)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from docuflow.utils.config import file_sha256


class ClassifierProtocol(Protocol):
    """Minimal predictor protocol used by FastAPI and CPU-only integration tests."""

    def is_loaded(self) -> bool: ...

    def predict_logits(self, img: Image.Image) -> np.ndarray: ...


class KerasClassifier:
    """Lazy TensorFlow/Keras classifier enforcing locked SHA-256 and stretch preprocessing."""

    def __init__(
        self,
        model_path: str | Path,
        expected_sha256: str,
        image_size: int,
        resize_mode: str = "stretch",
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.expected_sha256 = expected_sha256
        self.image_size = int(image_size)
        self.resize_mode = resize_mode
        self.device = device
        self._model = None
        self._infer_lock = threading.Lock()

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Classifier checkpoint not found: {self.model_path}")
        actual_sha = file_sha256(self.model_path)
        if actual_sha != self.expected_sha256:
            raise RuntimeError(
                f"Model SHA-256 mismatch: expected {self.expected_sha256}, got {actual_sha}"
            )
        import os

        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import keras
        import tensorflow as tf

        if self.device == "cpu":
            tf.config.set_visible_devices([], "GPU")
        intra = os.getenv("TF_NUM_INTRAOP_THREADS", "").strip()
        inter = os.getenv("TF_NUM_INTEROP_THREADS", "").strip()
        if intra:
            tf.config.threading.set_intra_op_parallelism_threads(int(intra))
        if inter:
            tf.config.threading.set_inter_op_parallelism_threads(int(inter))
        loaded = keras.models.load_model(self.model_path)
        if int(loaded.input_shape[1]) != self.image_size:
            raise RuntimeError(
                f"Loaded model input_shape {loaded.input_shape} != {self.image_size}"
            )
        # Run one dummy warmup prediction BEFORE exposing the model so TF graph tracing
        # completes prior to /ready returning 200 (avoids multi-second first-request spike).
        dummy = np.zeros((1, self.image_size, self.image_size, 3), dtype=np.float32)
        loaded.predict(dummy, verbose=0)
        self._model = loaded

    def is_loaded(self) -> bool:
        return self._model is not None

    def predict_logits(self, img: Image.Image) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Classifier model is not loaded.")
        gray = img if img.mode == "L" else img.convert("L")
        if self.resize_mode != "stretch":
            raise ValueError(f"Unsupported serving resize_mode: {self.resize_mode!r}")
        # Match dataset_tf.py stretch preprocessing: [0, 255] float32, 3 channels.
        resized = gray.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        batch = np.repeat(arr[None, :, :, None], repeats=3, axis=-1)
        with self._infer_lock:
            logits = self._model.predict(batch, verbose=0)
        return np.asarray(logits[0], dtype=np.float32)
