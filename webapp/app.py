
"""
MEDICAL DIAGNOSE
Task-specific Flask inference backend.

Tasks:
- Respiratory
- Brain MRI
- Skin

Experimental research demonstration only.
Not clinically validated.
"""

import os
import io
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import Image, ImageOps, UnidentifiedImageError

from flask import (
    Flask, render_template, request,
    redirect, url_for, jsonify
)

from werkzeug.utils import secure_filename


# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger("medical_diagnose")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "artifacts" / "models"

TEMPLATES_DIR = BASE_DIR / "webapp" / "templates"
STATIC_DIR = BASE_DIR / "webapp" / "static"

MAX_FILE_SIZE_MB = 16

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "bmp", "webp"
}

TASKS = {
    "respiratory": {
        "bundle": "respiratory_model_bundle.pt",
        "label": "Respiratory",
    },
    "brain": {
        "bundle": "brain_model_bundle.pt",
        "label": "Brain MRI",
    },
    "skin": {
        "bundle": "skin_model_bundle.pt",
        "label": "Skin",
    },
}

Image.MAX_IMAGE_PIXELS = 25_000_000

app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR)
)

app.config["MAX_CONTENT_LENGTH"] = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "local-development-only"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

log.info("Inference device: %s", device)


# ============================================================
# MODEL ARCHITECTURE
# Must match the training checkpoint exactly.
# ============================================================

class MedicalClassifier(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# PREPROCESSING
# Resize 256 -> center crop 224 -> ImageNet normalization.
# ============================================================

image_transform = transforms.Compose([
    transforms.Resize(
        256,
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# MODEL LOADING
# ============================================================

MODEL_REGISTRY = {}
MODEL_ERRORS = {}


def load_task_model(task):

    bundle_path = MODEL_DIR / TASKS[task]["bundle"]

    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Model bundle missing: {bundle_path}"
        )

    bundle = torch.load(
        bundle_path,
        map_location="cpu",
        weights_only=False
    )

    if bundle.get("format_version") != 1:
        raise ValueError("Unsupported model bundle version.")

    if bundle.get("task") != task:
        raise ValueError(
            f"Task mismatch in bundle: {bundle.get('task')}"
        )

    classes = bundle["classes"]

    if not isinstance(classes, list) or not classes:
        raise ValueError("Invalid class mapping.")

    # The saved backbone state contains MobileNet features.
    # Preserve the original MobileNet classifier structure
    # because its parameters are present in the saved backbone.
    # Inference uses features + avgpool, not this classifier.
    backbone = models.mobilenet_v3_small(weights=None)

    backbone.load_state_dict(
        bundle["backbone_state_dict"],
        strict=True
    )

    classifier = MedicalClassifier(
        num_classes=len(classes)
    )

    classifier.load_state_dict(
        bundle["classifier_state_dict"],
        strict=True
    )

    backbone = backbone.to(device).eval()
    classifier = classifier.to(device).eval()

    return {
        "backbone": backbone,
        "classifier": classifier,
        "classes": classes,
        "test_metrics": bundle.get("test_metrics", {}),
        "architecture": bundle.get("architecture", {}),
        "preprocessing": bundle.get("preprocessing", {}),
    }


def load_all_models():

    for task in TASKS:

        try:
            MODEL_REGISTRY[task] = load_task_model(task)
            MODEL_ERRORS.pop(task, None)

            log.info(
                "Loaded %s model: %s",
                task,
                MODEL_REGISTRY[task]["classes"]
            )

        except Exception as exc:
            MODEL_REGISTRY.pop(task, None)
            MODEL_ERRORS[task] = str(exc)

            log.exception(
                "Failed to load %s model",
                task
            )


load_all_models()


# ============================================================
# FLASK TEMPLATE CONTEXT
# Keeps the existing dashboard renderable until Step 4.
# ============================================================

@app.context_processor
def inject_template_context():

    return {
        "model_ready": len(MODEL_REGISTRY) == len(TASKS),
        "symptom_list": [],
        "available_tasks": TASKS,
        "model_status": {
            task: task in MODEL_REGISTRY
            for task in TASKS
        }
    }


# ============================================================
# INPUT VALIDATION
# ============================================================

def allowed_file(filename):

    if not filename or "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_EXTENSIONS


def prepare_image(file_storage):

    if file_storage is None or not file_storage.filename:
        raise ValueError("Please upload a medical image.")

    safe_name = secure_filename(file_storage.filename)

    if not safe_name or not allowed_file(safe_name):
        raise ValueError(
            "Unsupported file format. Use JPG, JPEG, PNG, BMP or WEBP."
        )

    raw = file_storage.read()

    if not raw:
        raise ValueError("The uploaded file is empty.")

    if len(raw) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError("Image exceeds the 16 MB upload limit.")

    try:
        with Image.open(io.BytesIO(raw)) as check:
            check.verify()

        with Image.open(io.BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            tensor = image_transform(image).unsqueeze(0)

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as exc:
        raise ValueError(
            "The uploaded file is not a valid supported image."
        ) from exc

    return tensor.to(device), safe_name


# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def predict_image(task, image_tensor):

    if task not in TASKS:
        raise ValueError("Unknown analysis task.")

    if task not in MODEL_REGISTRY:
        raise RuntimeError(
            f"{task} model is unavailable: "
            f"{MODEL_ERRORS.get(task, 'Unknown loading error')}"
        )

    model = MODEL_REGISTRY[task]

    features = model["backbone"].features(image_tensor)
    features = model["backbone"].avgpool(features)
    features = torch.flatten(features, 1)

    if features.shape[1] != 576:
        raise RuntimeError(
            f"Unexpected feature dimension: {features.shape[1]}"
        )

    logits = model["classifier"](features)

    scores = torch.softmax(logits, dim=1)[0]

    count = min(3, len(model["classes"]))
    values, indices = torch.topk(scores, k=count)

    predictions = []

    for score, index in zip(values.tolist(), indices.tolist()):

        predictions.append({
            "class": model["classes"][index],
            "score": round(score * 100, 2)
        })

    return predictions


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    return redirect(url_for("dashboard"))


@app.route("/dashboard")
def dashboard():

    return render_template(
        "index.html",
        model_ready=len(MODEL_REGISTRY) == len(TASKS)
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":
        return redirect(url_for("dashboard"))

    task = request.form.get("task", "").strip().lower()

    if task not in TASKS:
        return jsonify({
            "success": False,
            "error": "Select a valid task: respiratory, brain or skin."
        }), 400

    try:
        image_tensor, image_name = prepare_image(
            request.files.get("medical_image")
            or request.files.get("image")
        )

        predictions = predict_image(task, image_tensor)

    except ValueError as exc:
        return jsonify({
            "success": False,
            "error": str(exc)
        }), 400

    except RuntimeError as exc:
        log.exception("Inference failed")

        return jsonify({
            "success": False,
            "error": str(exc)
        }), 503

    except Exception:
        log.exception("Unexpected prediction error")

        return jsonify({
            "success": False,
            "error": "Prediction could not be completed."
        }), 500

    primary = predictions[0]
    metrics = MODEL_REGISTRY[task]["test_metrics"]

    # Retain compatibility with the existing result template
    # until the frontend is redesigned in Step 4.
    top3 = [
        (item["class"], item["score"])
        for item in predictions
    ]

    return render_template(
        "result.html",
        task=task,
        task_label=TASKS[task]["label"],
        predictions=predictions,
        top3=top3,
        disease=primary["class"],
        confidence=primary["score"],
        confidence_level="Uncalibrated model score",
        image_used=True,
        image_name=image_name,
        user_input=TASKS[task]["label"],
        detected_symptoms=[],
        specialist=None,
        emergency=False,
        num_diseases=len(MODEL_REGISTRY[task]["classes"]),
        test_metrics=metrics,
        disclaimer=(
            "Experimental research demonstration only. "
            "Not clinically validated and not a medical diagnosis."
        )
    )


@app.route("/health")
def health():

    status = {
        task: {
            "loaded": task in MODEL_REGISTRY,
            "classes": (
                MODEL_REGISTRY[task]["classes"]
                if task in MODEL_REGISTRY else []
            ),
            "error": MODEL_ERRORS.get(task)
        }
        for task in TASKS
    }

    all_ready = all(
        item["loaded"] for item in status.values()
    )

    return jsonify({
        "application": "Medical Diagnose",
        "status": "ready" if all_ready else "degraded",
        "device": str(device),
        "models_ready": len(MODEL_REGISTRY),
        "models_total": len(TASKS),
        "models": status,
        "clinical_validation": False
    }), (200 if all_ready else 503)


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Upload exceeds the 16 MB limit."
    }), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error": "Page not found."
    }), 404


@app.errorhandler(500)
def server_error(error):

    log.exception("Internal server error")

    return jsonify({
        "error": "An internal server error occurred."
    }), 500


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
