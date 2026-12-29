"""Thread-safe lazy model initialization and verified evaluation metadata."""
from pathlib import Path
from threading import Lock
import json
import logging
import hashlib
import numpy as np
from .config import CLASSES, IMAGE_SIZE, ARTIFACTS, MODEL_PATH, METRICS_PATH
from .model import preprocess_image

log = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Classifier:
    def __init__(self, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH):
        self.model_path, self.metrics_path = Path(model_path), Path(metrics_path)
        self.lock = Lock()
        self.model = None
        self.signature = None
        self.digest = None
        self.load_error = None

    def _signature(self):
        try:
            stat = self.model_path.stat()
            return (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except FileNotFoundError:
            return None

    def ready(self) -> bool:
        with self.lock:
            return self._load_locked()

    def _load_locked(self) -> bool:
        signature = self._signature()
        if signature is None:
            self.model = self.signature = self.digest = None
            self.load_error = "No trained model found. Run python train.py to train it."
            return False
        if signature == self.signature:
            return self.model is not None
        self.signature = signature
        self.digest = self.model = None
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(self.model_path, compile=False)
            if tuple(model.input_shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE, 3) or model.output_shape[-1] != len(CLASSES):
                raise ValueError("Unexpected model input or output shape.")
            self.digest = file_sha256(self.model_path)
            self.model = model
            self.load_error = None
            return True
        except Exception:
            log.exception("Unable to load the trained model")
            self.load_error = "The model couldn't be loaded. Check your dependencies or retrain it."
            return False

    def status(self) -> dict:
        ready = self.ready()
        examples = [c.lower() for c in CLASSES if (self.model_path.parent / 'samples' / (c.lower() + '.png')).is_file()] if ready else []
        return {"ready": ready, "message": self.load_error, "classes": list(CLASSES),
                "input_size": IMAGE_SIZE, "architecture": "3-block CNN", "examples": examples}

    def metrics(self):
        if not self.ready():
            return None
        with self.lock:
            try:
                payload = json.loads(self.metrics_path.read_text(encoding="utf-8"))
                if payload.get("model_sha256") != self.digest or payload.get("classes") != list(CLASSES):
                    return None
                return payload
            except (OSError, ValueError, AttributeError):
                return None

    def predict(self, data: bytes) -> dict:
        with self.lock:
            if not self._load_locked():
                raise ModelUnavailable(self.load_error)
            batch = preprocess_image(data)
            scores = np.asarray(self.model.predict(batch, verbose=0))[0]
            if scores.shape != (len(CLASSES),) or not np.isfinite(scores).all() or np.any(scores < 0):
                raise ModelUnavailable("The model returned an invalid prediction. Retrain it and try again.")
            rankings = sorted(zip(CLASSES, map(float, scores)), key=lambda item: item[1], reverse=True)
            return {"label": rankings[0][0], "confidence": rankings[0][1],
                    "probabilities": [{"label": name, "probability": score} for name, score in rankings]}


classifier = Classifier()
