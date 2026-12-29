from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("LENSLAB_ARTIFACTS", str(ROOT / "artifacts"))).resolve()
MODEL_PATH = ARTIFACTS / "cifar10.keras"
METRICS_PATH = ARTIFACTS / "metrics.json"
CLASSES = ("Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")
IMAGE_SIZE = 32
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
