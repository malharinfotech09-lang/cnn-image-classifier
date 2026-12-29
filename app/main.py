"""FastAPI routes for the local LensLab web application."""
from time import perf_counter
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from .config import ARTIFACTS, CLASSES, MAX_UPLOAD_BYTES, ROOT
from .model import InvalidImage, validate_image
from .service import ModelUnavailable, classifier

app = FastAPI(title="LensLab CNN API", version="1.0.0", description="CIFAR-10 image classification with a custom Keras CNN.")
STATIC = ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return classifier.status()


@app.get("/api/metrics")
def metrics():
    result = classifier.metrics()
    return {"available": result is not None, "metrics": result}


@app.get("/api/examples/{label}", include_in_schema=False)
def example(label: str):
    if label not in [c.lower() for c in CLASSES]:
        raise HTTPException(404, "Unknown class.")
    path = ARTIFACTS / "samples" / f"{label}.png"
    if not path.is_file():
        raise HTTPException(404, "Train the model to generate example images.")
    return FileResponse(path, media_type="image/png")


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)):
    try:
        data = await image.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await image.close()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 10 MB limit.")
    started = perf_counter()
    try:
        width, height = await run_in_threadpool(validate_image, data)
        prediction = await run_in_threadpool(classifier.predict, data)
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(503, "Inference dependencies are missing. Install requirements.txt.") from exc
    return JSONResponse({**prediction, "width": width, "height": height,
                         "elapsed_ms": round((perf_counter() - started) * 1000, 1)})
