import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient

from app.config import CLASSES
from app.main import app
from app.model import InvalidImage, validate_image, build_model, preprocess_image
from app.service import Classifier, ModelUnavailable


def png_bytes():
    stream=io.BytesIO()
    Image.new("RGB", (40, 30), (200, 25, 40)).save(stream, format="PNG")
    return stream.getvalue()


class ValidationTests(unittest.TestCase):
    def test_valid_image(self):
        self.assertEqual(validate_image(png_bytes()),(40,30))

    def test_bad_image(self):
        with self.assertRaises(InvalidImage):
            validate_image(b"not an image")

    def test_empty_image(self):
        with self.assertRaises(InvalidImage):
            validate_image(b"")

    def test_untrained_classifier(self):
        with tempfile.TemporaryDirectory() as folder:
            c=Classifier(Path(folder)/"missing.keras",Path(folder)/"metrics.json")
            self.assertFalse(c.status()["ready"])
            self.assertIsNone(c.metrics())
            with self.assertRaises(ModelUnavailable):
                c.predict(png_bytes())


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)

    def test_home(self):
        response=self.client.get("/")
        self.assertEqual(response.status_code,200)
        self.assertIn("LensLab",response.text)

    def test_invalid_upload(self):
        response=self.client.post("/api/predict",files={"image":("bad.png",b"broken","image/png")})
        self.assertEqual(response.status_code,400)

    def test_large_upload(self):
        response=self.client.post("/api/predict",files={"image":("large.png",b"x"*(10*1024*1024+1),"image/png")})
        self.assertEqual(response.status_code,413)

    def test_missing_model(self):
        with patch("app.main.classifier.predict",side_effect=ModelUnavailable("Train the model first.")):
            response=self.client.post("/api/predict",files={"image":("sample.png",png_bytes(),"image/png")})
        self.assertEqual(response.status_code,503)

    def test_prediction_response(self):
        # A synthetic predictor fixture verifies the HTTP contract, not learned accuracy.
        fixture={"label":"Cat","confidence":0.8,"probabilities":[{"label":c,"probability":0.8 if c=="Cat" else 0.2/9} for c in CLASSES]}
        with patch("app.main.classifier.predict",return_value=fixture):
            response=self.client.post("/api/predict",files={"image":("sample.png",png_bytes(),"image/png")})
        self.assertEqual(response.status_code,200)
        payload=response.json()
        self.assertEqual(payload["label"],"Cat")
        self.assertEqual(payload["width"],40)
        self.assertEqual(len(payload["probabilities"]),10)
        self.assertGreaterEqual(payload["elapsed_ms"],0)

    def test_unknown_example(self):
        self.assertEqual(self.client.get("/api/examples/unknown").status_code,404)

    def test_status(self):
        self.assertEqual(self.client.get("/api/status").json()["classes"],list(CLASSES))


# These tests exercise actual OpenCV and TensorFlow when dependencies are installed.
try:
    import cv2
except ImportError:
    cv2=None
try:
    import tensorflow as tf
except ImportError:
    tf=None


@unittest.skipIf(cv2 is None,"OpenCV is not installed")
class OpenCVTests(unittest.TestCase):
    def test_preprocessing(self):
        result=preprocess_image(png_bytes())
        self.assertEqual(result.shape,(1,32,32,3))
        self.assertEqual(result.dtype,np.uint8)
        self.assertEqual(tuple(result[0,0,0]),(200,25,40))


@unittest.skipIf(tf is None,"TensorFlow is not installed")
class ModelTests(unittest.TestCase):
    def test_cnn_forward_and_train(self):
        model=build_model()
        batch=np.zeros((2,32,32,3),dtype=np.uint8)
        model.train_on_batch(batch,np.array([0,1]))
        probs=model(batch,training=False).numpy()
        self.assertEqual(probs.shape,(2,10))
        np.testing.assert_allclose(probs.sum(axis=1),np.ones(2),atol=1e-5)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"sample.keras"
            model=build_model()
            model.save(path)
            c=Classifier(path,Path(folder)/"metrics.json")
            self.assertTrue(c.ready())
            self.assertIsNone(c.metrics())


if __name__ == "__main__":
    unittest.main()
