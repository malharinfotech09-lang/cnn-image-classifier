"""Model architecture and shared image preprocessing."""
from io import BytesIO
import warnings
import numpy as np
from PIL import Image, UnidentifiedImageError
from .config import CLASSES, IMAGE_SIZE, MAX_PIXELS, MAX_UPLOAD_BYTES


class InvalidImage(ValueError):
    """Image could not be safely decoded."""


def validate_image(data: bytes) -> tuple[int, int]:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise InvalidImage("Choose a non-empty image smaller than 10 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise InvalidImage("Only JPEG, PNG and WebP images are supported.")
                width, height = image.size
                if width * height > MAX_PIXELS:
                    raise InvalidImage("Image is too large. Maximum resolution is 20 megapixels.")
                image.verify()
                return width, height
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning, ValueError, SyntaxError) as exc:
        raise InvalidImage("This file is not a readable image. Try a different JPEG, PNG or WebP.") from exc


def preprocess_image(data: bytes) -> np.ndarray:
    """Decode BGR with OpenCV, convert to RGB, resize, return a batch of uint8. The model scales pixels."""
    validate_image(data)
    import cv2
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise InvalidImage("OpenCV could not decode this image.")
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_AREA if min(rgb.shape[:2]) >= IMAGE_SIZE else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation)
    return np.expand_dims(resized, axis=0)


def build_model():
    """Build an original three-block convolutional network for CIFAR-10."""
    import tensorflow as tf
    from tensorflow.keras import layers

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.1),
    ], name="augmentation")
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="rgb_image", dtype="uint8")
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 255, name="normalize_pixels")(x)
    for filters, dropout in [(32, 0.15), (64, 0.25), (128, 0.35)]:
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="lenslab_cifar10_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
