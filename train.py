"""Train and evaluate the CIFAR-10 CNN; no fabricated accuracy or metrics."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os

from app.config import ARTIFACTS, CLASSES, IMAGE_SIZE
from app.model import build_model
from app.service import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch-size must be positive')

    import numpy as np
    import cv2
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

    tf.keras.utils.set_random_seed(args.seed)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train, y_test = y_train.ravel(), y_test.ravel()
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.1, stratify=y_train, random_state=args.seed)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = build_model()
    model.summary()
    checkpoint = output / '.best.keras'
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=args.epochs, batch_size=args.batch_size, callbacks=[
        tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor='val_loss', save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5),
    ])
    best = tf.keras.models.load_model(checkpoint)
    probabilities = best.predict(x_test, batch_size=args.batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    labels = list(range(len(CLASSES)))
    report = classification_report(y_test, predictions, labels=labels, target_names=list(CLASSES),
                                   output_dict=True, zero_division=0)
    metrics = {
        'dataset': 'CIFAR-10', 'classes': list(CLASSES), 'input_size': IMAGE_SIZE,
        'train_count': len(x_train), 'validation_count': len(x_val), 'test_count': len(x_test),
        'epochs_run': len(history.epoch), 'best_epoch': int(np.argmin(history.history['val_loss'])) + 1,
        'parameters': best.count_params(), 'seed': args.seed, 'batch_size': args.batch_size,
        'trained_at': datetime.now(timezone.utc).isoformat(), 'model_sha256': file_sha256(checkpoint),
        'accuracy': float(accuracy_score(y_test, predictions)),
        'precision': float(precision_score(y_test, predictions, average='macro', zero_division=0)),
        'recall': float(recall_score(y_test, predictions, average='macro', zero_division=0)),
        'f1': float(f1_score(y_test, predictions, average='macro', zero_division=0)),
        'confusion_matrix': confusion_matrix(y_test, predictions, labels=labels).tolist(),
        'classification_report': report,
        'history': {key: [float(v) for v in values] for key, values in history.history.items()},
    }
    samples = output / 'samples'
    samples.mkdir(exist_ok=True)
    for index, label in enumerate(CLASSES):
        # Deterministically selected held-out example, not cherry-picked by correctness.
        image = x_test[np.flatnonzero(y_test == index)[0]]
        cv2.imwrite(str(samples / f'{label.lower()}.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    tmp_metrics = output / '.metrics.json'
    tmp_metrics.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding='utf-8')
    # The API checks the hash before serving evaluation metrics to prevent stale reports.
    os.replace(checkpoint, output / 'cifar10.keras')
    os.replace(tmp_metrics, output / 'metrics.json')
    print(f"\nSaved model and metrics to {output}")
    print(f"Test accuracy: {metrics['accuracy']:.2%} | Macro precision: {metrics['precision']:.2%} | Macro F1: {metrics['f1']:.2%}")


if __name__ == '__main__':
    main()
