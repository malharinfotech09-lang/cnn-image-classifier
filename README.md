# LensLab — CNN Image Classification

A complete deep learning project for multi-class image classification with an original responsive dashboard, a custom TensorFlow/Keras CNN, OpenCV image preprocessing and a FastAPI inference service. The default dataset is **CIFAR-10** (10 object categories).

## Features

- Drag-and-drop image upload with preview, file validation and a 10 MB limit.
- CNN inference, top prediction, confidence ring and all ten softmax probabilities.
- Actual held-out test accuracy, macro precision, macro recall, macro F1, class-wise statistics, training/validation curves and an interactive confusion matrix.
- Architecture overview and an in-session prediction history.
- JPEG, PNG and WebP uploads; OpenCV RGB conversion and 32 × 32 resizing.
- Data augmentation, batch normalization, dropout, early stopping and learning-rate reduction.
- Interactive OpenAPI documentation at `/docs`.
- Responsive, dependency-free HTML/CSS/JavaScript frontend (no Node.js or external CDN required).

> **Model status:** The source repository intentionally contains no pretrained weights or fabricated metrics. Run the training command once to produce the model and actual evaluation results. The interface is usable for preview before training, but classifications remain disabled until a model is loaded.

## Quick preview (no installation)

Open **`preview.html`** in a web browser to explore the design, navigate between pages, and try image preview. This is a standalone frontend-only preview, not the actual inference service. It deliberately does not generate example predictions or test scores.

To rebuild the preview after editing the frontend, run `python tools/build_preview.py`.

## 1. Set up the project

Requirements: Python 3.11 or 3.12 recommended, pip, and an internet connection for dependency installation and the first CIFAR-10 download. A GPU is optional; CPU training can take significantly longer. TensorFlow GPU support varies across platforms.

```bash
python -m venv .venv
```

Activate the virtual environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Train the CNN

```bash
python train.py --epochs 30 --batch-size 128
```

The script downloads CIFAR-10 using Keras, performs a stratified 45,000/5,000 train/validation split, trains the network and evaluates the checkpoint with the lowest validation loss on the untouched 10,000-image test set. It writes:

| Artifact | Description |
| --- | --- |
| `artifacts/cifar10.keras` | Saved Keras model |
| `artifacts/metrics.json` | Real test metrics, history, per-class report and confusion matrix |
| `artifacts/samples/` | One held-out test image per category for trying the app |

For a quick smoke run, use `python train.py --epochs 1`. A one-epoch run does not establish strong accuracy.

The metrics include a SHA-256 hash of the model so the application will not display an unrelated evaluation report. All trained outputs are ignored by Git by default to avoid accidentally committing large binaries or dataset images.

## 3. Launch the frontend

```bash
python run.py
```

Open **http://127.0.0.1:8000**. Upload an image, then click **Classify image**. Use **Model evaluation** to inspect the measured metrics, the confusion matrix, and training/validation history. For development, you can also run `uvicorn app.main:app --reload`.

You can start the interface before training finishes. Once a trained file is available, click the refresh button in the app (or reload the page).

## CNN architecture

| Stage | Output |
| --- | --- |
| Input / augmentation / rescaling | 32 × 32 × 3 |
| Conv2D × 2 (32 filters), BN, ReLU, MaxPool, Dropout 0.15 | 16 × 16 × 32 |
| Conv2D × 2 (64 filters), BN, ReLU, MaxPool, Dropout 0.25 | 8 × 8 × 64 |
| Conv2D × 2 (128 filters), BN, ReLU, MaxPool, Dropout 0.35 | 4 × 4 × 128 |
| Global average pooling, Dense 128, Dropout 0.40 | 128 |
| Dense + softmax | 10 class probabilities |

The model uses Adam with sparse categorical cross-entropy. Augmentation includes horizontal flipping, translation, rotation and zoom; augmentation is active only during training. Image preprocessing uses OpenCV to decode the upload, convert BGR to RGB and resize to 32 × 32. Normalization is included within the model.

### Supported classes

Airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

The CNN always chooses among these categories; it is not an open-vocabulary classifier. Softmax confidence is not a calibrated probability of being correct. Uploaded images containing multiple objects or objects outside the dataset may be misclassified.

## Evaluation methodology

- **Accuracy:** fraction of correct classifications on the held-out test set.
- **Macro precision:** unweighted mean class-wise precision.
- **Macro recall:** unweighted mean class-wise recall.
- **Macro F1:** unweighted mean class-wise F1.
- **Confusion matrix:** actual classes are rows, predicted classes are columns; the dashboard can show counts or row-normalized percentages.

Do not report an accuracy figure until training finishes. The dashboard displays the actual measured values, not hardcoded example scores.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/api/status` | Model readiness and supported classes |
| POST | `/api/predict` | Multipart form field `image`; returns label, confidence, probabilities, dimensions, elapsed time |
| GET | `/api/metrics` | Evaluation metrics, if available and matching the loaded model |
| GET | `/api/examples/{label}` | Held-out sample image (after training) |

```bash
curl -X POST -F "image=@your-image.jpg" http://127.0.0.1:8000/api/predict
```

## Project structure

```text
cnn-image-classifier/
├── app/
│   ├── config.py           # Class labels and paths
│   ├── model.py            # CNN architecture and OpenCV preprocessing
│   ├── service.py          # Model loading and prediction
│   ├── main.py             # FastAPI endpoints
│   └── static/
│       ├── index.html      # Dashboard structure
│       ├── styles.css      # Responsive design
│       └── app.js          # Client-side UI and API calls
├── artifacts/              # Generated model and metrics
├── tests/test_app.py        # Unit and API tests
├── tools/build_preview.py   # Offline preview generator
├── .github/workflows/       # CI and optional training workflow
├── preview.html             # Offline interface preview
├── train.py
├── run.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The automated tests cover validation, HTTP errors, inference response structure, CNN forward/training smoke checks, model serialization and OpenCV pixel preprocessing. The TensorFlow and OpenCV checks require their respective packages; there is no mocked claim of training accuracy.

## Upload to GitHub

1. Create a new empty repository, for example `cnn-image-classifier`.
2. Extract the ZIP and open a terminal inside the project folder (where this README is located).
3. Execute the following commands, substituting your GitHub username:

```bash
git init
git add .
git commit -m "Build LensLab CNN image classification app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/cnn-image-classifier.git
git push -u origin main
```

Alternatively, use GitHub's web interface to upload the extracted files. Use Git commands to ensure hidden files, including `.github/workflows` and `.gitignore`, are included. Do not upload the ZIP instead of the source files.

GitHub Actions runs the tests on push/pull requests. You may optionally use the manual **Train CNN** action to train on an Actions runner and download its model artifacts; extract its contents inside `artifacts/` and run the application locally. Training consumes GitHub Actions minutes and may take a long time depending on the runner.

GitHub Pages is static hosting only; it cannot run the TensorFlow/FastAPI inference backend. Use a Python-capable host if you want a public, functioning deployment. The standalone preview can be hosted as static HTML. The default app is intended for local demonstration; public deployment would require appropriate request limits, authentication if needed, monitoring and security configuration.

## Dataset

[CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) (Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton). The original dataset is downloaded by Keras and is not bundled in this source repository.
