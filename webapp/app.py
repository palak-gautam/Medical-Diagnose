
"""
MEDICAL DIAGNOSE
Flask Inference Server
Multimodal AI Prototype | CNN + NLP + PEPA

Routes:
GET  /          Homepage (uses index.html)
GET  /dashboard Diagnosis workspace
POST /predict   Model inference
GET  /predict   Redirect to dashboard
GET  /health    System and artifact status

Important:
This is an experimental AI demonstration, not a
clinically validated diagnostic system.
"""

import os
import re
import io
import csv
import pickle
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import (
    Image,
    UnidentifiedImageError,
    ImageFile
)

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify
)

from werkzeug.utils import secure_filename


# ================================================================
# 1. CONFIGURATION
# ================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

log = logging.getLogger("medical_diagnose")

BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "results"

TEMPLATES_DIR = BASE_DIR / "webapp" / "templates"
STATIC_DIR = BASE_DIR / "webapp" / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "bmp", "webp"
}

MAX_FILE_SIZE_MB = 16
MAX_SYMPTOM_LENGTH = 5000
IMG_SIZE = (224, 224)

# Prevent extremely large uploaded images from exhausting memory.
Image.MAX_IMAGE_PIXELS = 25_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR)
)

app.config["MAX_CONTENT_LENGTH"] = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

# Set SECRET_KEY as an environment variable for deployment.
# The application does not depend on Flask sessions for inference.
app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "local-medical-diagnose-development-only"
)


# ================================================================
# 2. DEVICE
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

log.info("Inference device: %s", device)

if torch.cuda.is_available():
    log.info(
        "GPU: %s",
        torch.cuda.get_device_name(0)
    )


# ================================================================
# 3. MODEL ARCHITECTURE
#
# These layers must match the training architecture exactly.
# Do not modify them without checking the training notebook.
# ================================================================

class NLPEncoder(nn.Module):

    def __init__(self, input_dim=500, embed_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, embed_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class CNNEncoder(nn.Module):

    def __init__(self, embed_dim=128, freeze_base=True):
        super().__init__()

        # Trained weights are loaded from model_best.pth.
        # No ImageNet download is required here.
        base = models.efficientnet_b0(weights=None)

        self.features = base.features
        self.avgpool = base.avgpool

        if freeze_base:
            for parameter in self.features.parameters():
                parameter.requires_grad = False

        self.head = nn.Sequential(
            nn.Flatten(),

            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, embed_dim),
            nn.ReLU()
        )

    def forward(self, x):

        features = self.features(x)
        pooled = self.avgpool(features)

        return self.head(pooled)


class PEPAModule(nn.Module):

    def __init__(
        self,
        img_dim=128,
        txt_dim=128,
        hidden_dim=64
    ):
        super().__init__()

        self.gate_h = nn.Linear(
            img_dim + txt_dim,
            hidden_dim
        )

        self.gate_o = nn.Linear(
            hidden_dim,
            img_dim
        )

        self.txt_proj = nn.Linear(
            txt_dim,
            img_dim
        )

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, f_img, f_txt):

        combined = torch.cat(
            [f_img, f_txt],
            dim=1
        )

        hidden = self.relu(
            self.gate_h(combined)
        )

        alpha = self.sigmoid(
            self.gate_o(hidden)
        )

        weighted_image = alpha * f_img

        weighted_text = (
            (1 - alpha)
            * self.relu(self.txt_proj(f_txt))
        )

        return weighted_image + weighted_text


class MedAIPipeline(nn.Module):

    def __init__(
        self,
        num_classes,
        tfidf_dim=500,
        embed_dim=128,
        use_dropout=True,
        freeze_cnn=True
    ):
        super().__init__()

        self.cnn_enc = CNNEncoder(
            embed_dim=embed_dim,
            freeze_base=freeze_cnn
        )

        self.nlp_enc = NLPEncoder(
            input_dim=tfidf_dim,
            embed_dim=embed_dim
        )

        self.pepa = PEPAModule(
            img_dim=embed_dim,
            txt_dim=embed_dim
        )

        classifier_layers = [
            nn.Linear(embed_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU()
        ]

        if use_dropout:
            classifier_layers.append(
                nn.Dropout(0.4)
            )

        classifier_layers.extend([
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        ])

        self.classifier = nn.Sequential(
            *classifier_layers
        )

    def forward(self, img, text):

        image_features = self.cnn_enc(img)
        text_features = self.nlp_enc(text)

        fused_features = self.pepa(
            image_features,
            text_features
        )

        return self.classifier(fused_features)


# ================================================================
# 4. ARTIFACT LOADING
# ================================================================

model = None
encoder = None
vectorizer = None

symptom_cols = []
model_config = {}

artifact_errors = []


def load_pickle(filename):

    path = ARTIFACTS_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing artifact: {path}"
        )

    with open(path, "rb") as file:
        return pickle.load(file)


def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Checkpoint is not a valid state dictionary."
        )

    # Support common checkpoint formats.
    for key in (
        "state_dict",
        "model_state_dict",
        "model"
    ):
        if key in checkpoint and isinstance(
            checkpoint[key], dict
        ):
            checkpoint = checkpoint[key]
            break

    # Handle DataParallel checkpoints.
    if checkpoint and all(
        key.startswith("module.")
        for key in checkpoint.keys()
        if isinstance(key, str)
    ):
        checkpoint = {
            key.replace("module.", "", 1): value
            for key, value in checkpoint.items()
        }

    return checkpoint


def load_artifacts():

    global model
    global encoder
    global vectorizer
    global symptom_cols
    global model_config

    artifact_errors.clear()

    try:

        model_config = load_pickle(
            "model_config.pkl"
        )

        encoder = load_pickle(
            "encoder.pkl"
        )

        vectorizer = load_pickle(
            "vectorizer.pkl"
        )

        try:
            symptom_cols = load_pickle(
                "symptom_cols.pkl"
            )
        except FileNotFoundError:
            symptom_cols = []
            log.warning(
                "symptom_cols.pkl not found."
            )

        if not isinstance(model_config, dict):
            raise ValueError(
                "model_config.pkl must contain a dictionary."
            )

        required_keys = [
            "num_classes",
            "tfidf_dim",
            "embed_dim",
            "use_dropout"
        ]

        missing_keys = [
            key for key in required_keys
            if key not in model_config
        ]

        if missing_keys:
            raise ValueError(
                "Missing model configuration keys: "
                + ", ".join(missing_keys)
            )

        num_classes = int(
            model_config["num_classes"]
        )

        tfidf_dim = int(
            model_config["tfidf_dim"]
        )

        embed_dim = int(
            model_config["embed_dim"]
        )

        if num_classes != len(encoder.classes_):
            raise ValueError(
                "Configured class count does not match "
                "the label encoder."
            )

        if hasattr(vectorizer, "vocabulary_"):
            actual_tfidf_dim = len(
                vectorizer.vocabulary_
            )
        else:
            actual_tfidf_dim = len(
                vectorizer.get_feature_names_out()
            )

        if tfidf_dim != actual_tfidf_dim:
            raise ValueError(
                f"TF-IDF mismatch: config={tfidf_dim}, "
                f"vectorizer={actual_tfidf_dim}."
            )

        weights_path = (
            ARTIFACTS_DIR / "model_best.pth"
        )

        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint: {weights_path}"
            )

        try:
            checkpoint = torch.load(
                weights_path,
                map_location=device,
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                weights_path,
                map_location=device
            )

        state_dict = extract_state_dict(
            checkpoint
        )

        new_model = MedAIPipeline(
            num_classes=num_classes,
            tfidf_dim=tfidf_dim,
            embed_dim=embed_dim,
            use_dropout=bool(
                model_config["use_dropout"]
            ),
            freeze_cnn=bool(
                model_config.get("freeze_cnn", True)
            )
        ).to(device)

        # Strict loading prevents silent architecture mismatches.
        new_model.load_state_dict(
            state_dict,
            strict=True
        )

        new_model.eval()

        model = new_model

        log.info(
            "Model artifacts loaded successfully."
        )

        log.info(
            "Number of classes: %d",
            num_classes
        )

        log.info(
            "TF-IDF dimensions: %d",
            tfidf_dim
        )

    except Exception as error:

        model = None
        artifact_errors.append(str(error))

        log.exception(
            "Model loading failed: %s",
            error
        )


load_artifacts()


def is_model_ready():

    return all([
        model is not None,
        encoder is not None,
        vectorizer is not None
    ])


# ================================================================
# 5. HOMEPAGE METRICS
# ================================================================

def load_homepage_accuracy():

    # Do not invent or display fallback performance figures.
    default_top1 = "—"
    default_top3 = "—"

    csv_path = (
        RESULTS_DIR / "ablation_results.csv"
    )

    if not csv_path.is_file():
        return default_top1, default_top3

    try:

        with open(
            csv_path,
            "r",
            encoding="utf-8-sig"
        ) as file:

            rows = list(
                csv.DictReader(file)
            )

        selected = next(
            (
                row for row in rows
                if str(
                    row.get("variant", "")
                ).strip().upper() == "A7"
            ),
            None
        )

        if not selected:
            return default_top1, default_top3

        top1 = float(selected["top1"])
        top3 = float(selected["top3"])

        return (
            f"{top1:.2f}",
            f"{top3:.2f}"
        )

    except Exception:

        log.exception(
            "Unable to load homepage metrics."
        )

        return default_top1, default_top3


HOME_TOP1, HOME_TOP3 = load_homepage_accuracy()


@app.context_processor
def inject_homepage_metrics():

    return {
        "top1_accuracy": HOME_TOP1,
        "top3_accuracy": HOME_TOP3
    }


# ================================================================
# 6. IMAGE PREPROCESSING
# ================================================================

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def preprocess_image(file_storage):

    try:

        raw_bytes = file_storage.read()

        if not raw_bytes:
            raise ValueError(
                "The uploaded image is empty."
            )

        with Image.open(
            io.BytesIO(raw_bytes)
        ) as image:

            image.verify()

        with Image.open(
            io.BytesIO(raw_bytes)
        ) as image:

            image = image.convert("RGB")

            tensor = IMG_TRANSFORM(
                image
            ).unsqueeze(0)

        return tensor

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as error:

        raise ValueError(
            "The uploaded file is not a valid or "
            "supported image."
        ) from error


def get_zero_image():

    # Kept for compatibility with the existing model.
    # This is not a learned missing-image representation.
    return torch.zeros(
        1,
        3,
        IMG_SIZE[0],
        IMG_SIZE[1]
    )


# ================================================================
# 7. SYMPTOM ALIASES
# ================================================================

ALIASES = {

    "shortness of breath": [
        "breathless",
        "cant breathe",
        "difficulty breathing",
        "breathing problem",
        "out of breath",
        "dyspnea"
    ],

    "cough": [
        "dry cough",
        "wet cough",
        "persistent cough",
        "coughing"
    ],

    "chest tightness": [
        "tight chest",
        "pressure in chest",
        "chest heaviness"
    ],

    "headache": [
        "head pain",
        "head ache",
        "migraine",
        "head hurts"
    ],

    "sharp chest pain": [
        "chest pain",
        "chest ache",
        "heart pain",
        "angina",
        "stabbing chest"
    ],

    "abdominal pain": [
        "stomach pain",
        "belly pain",
        "tummy ache",
        "stomach ache",
        "gut pain"
    ],

    "back pain": [
        "lower back pain",
        "spine pain",
        "backache",
        "back hurts"
    ],

    "joint pain": [
        "joint ache",
        "arthralgia",
        "bone pain",
        "joints hurt"
    ],

    "sore throat": [
        "throat pain",
        "pharyngitis",
        "throat hurts"
    ],

    "dizziness": [
        "dizzy",
        "lightheaded",
        "giddy",
        "vertigo",
        "spinning"
    ],

    "fever": [
        "high temperature",
        "high temp",
        "pyrexia",
        "hot body",
        "feverish"
    ],

    "fatigue": [
        "tired",
        "tiredness",
        "exhaustion",
        "lethargy",
        "no energy",
        "worn out"
    ],

    "weakness": [
        "weak",
        "no strength",
        "body weakness",
        "feeling weak"
    ],

    "nausea": [
        "feel sick",
        "queasy",
        "nauseated",
        "sick to stomach"
    ],

    "vomiting": [
        "throwing up",
        "puking",
        "being sick",
        "retching"
    ],

    "diarrhea": [
        "loose stools",
        "watery stool",
        "loose motions",
        "diarrhoea"
    ],

    "rash": [
        "skin rash",
        "hives",
        "itchy skin",
        "red spots",
        "breakout"
    ],

    "itching of skin": [
        "itching",
        "itchy",
        "skin itching",
        "pruritus"
    ],

    "blurred vision": [
        "blurry vision",
        "vision problems",
        "cant see clearly",
        "fuzzy vision"
    ],

    "palpitations": [
        "heart racing",
        "heart fluttering",
        "fast heartbeat",
        "heart pounding"
    ]
}


def parse_symptoms(user_input):

    clean = re.sub(
        r"[^a-zA-Z\s,]",
        " ",
        user_input.lower().strip()
    )

    clean = re.sub(
        r"\s+",
        " ",
        clean
    ).strip()

    detected = []

    for column in symptom_cols:

        column_clean = (
            str(column)
            .replace("_", " ")
            .lower()
            .strip()
        )

        found = False

        if re.search(
            r"\b" + re.escape(column_clean) + r"\b",
            clean
        ):
            found = True

        else:

            for alias in ALIASES.get(
                column_clean,
                []
            ):

                if re.search(
                    r"\b" + re.escape(alias) + r"\b",
                    clean
                ):
                    found = True
                    break

        if found:

            detected.append(
                str(column)
                .replace("_", " ")
                .title()
            )

    return clean, sorted(set(detected))


# ================================================================
# 8. EMERGENCY WARNING
# ================================================================

EMERGENCY_KEYWORDS = [

    "chest pain",
    "heart attack",
    "shortness of breath",
    "difficulty breathing",
    "cant breathe",
    "loss of consciousness",
    "unconscious",
    "fainted",
    "passed out",
    "severe bleeding",
    "heavy bleeding",
    "stroke",
    "face drooping",
    "arm weakness",
    "speech difficulty",
    "sudden severe headache",
    "worst headache",
    "paralysis",
    "unable to move",
    "seizure",
    "convulsion",
    "throat closing",
    "anaphylaxis"
]


def check_emergency(text):

    text_lower = text.lower()

    for keyword in EMERGENCY_KEYWORDS:

        pattern = (
            r"\b" + re.escape(keyword) + r"\b"
        )

        for match in re.finditer(
            pattern,
            text_lower
        ):

            preceding = text_lower[
                max(0, match.start() - 35):
                match.start()
            ]

            # Limited text matching only.
            # This is not a validated emergency detector.
            negation = re.search(
                r"\b(no|not|never|without|don't|do not|"
                r"doesn't|does not|denies|denied)\b"
                r"(?:\s+\w+){0,3}\s*$",
                preceding
            )

            if not negation:
                return True

    return False


# ================================================================
# 9. SPECIALIST SUGGESTIONS
# ================================================================

SPECIALIST_MAP = {

    "heart": "Cardiologist",
    "cardiac": "Cardiologist",
    "arrhythmia": "Cardiologist",

    "asthma": "Pulmonologist",
    "lung": "Pulmonologist",
    "pneumonia": "Pulmonologist",
    "bronchitis": "Pulmonologist",
    "pulmonary": "Pulmonologist",

    "brain": "Neurologist",
    "neurol": "Neurologist",
    "migraine": "Neurologist",
    "epilepsy": "Neurologist",
    "stroke": "Neurologist",
    "parkinson": "Neurologist",
    "alzheimer": "Neurologist",

    "depression": "Psychiatrist",
    "anxiety": "Psychiatrist",
    "bipolar": "Psychiatrist",

    "gastro": "Gastroenterologist",
    "liver": "Gastroenterologist",
    "stomach": "Gastroenterologist",
    "colon": "Gastroenterologist",

    "diabetes": "Endocrinologist",
    "thyroid": "Endocrinologist",
    "hormone": "Endocrinologist",

    "skin": "Dermatologist",
    "dermat": "Dermatologist",
    "eczema": "Dermatologist",

    "kidney": "Nephrologist",
    "renal": "Nephrologist",

    "bladder": "Urologist",
    "urinary": "Urologist",
    "prostate": "Urologist",

    "eye": "Ophthalmologist",
    "vision": "Ophthalmologist",
    "cataract": "Ophthalmologist",

    "joint": "Rheumatologist",
    "arthritis": "Rheumatologist",

    "fracture": "Orthopaedic Surgeon",
    "bone": "Orthopaedic Surgeon",

    "cancer": "Oncologist",
    "tumor": "Oncologist",
    "lymphoma": "Oncologist",

    "vaginal": "Gynaecologist",
    "uterine": "Gynaecologist",
    "ovarian": "Gynaecologist",

    "throat": "ENT Specialist",
    "sinus": "ENT Specialist",
    "nasal": "ENT Specialist"
}


def recommend_specialist(disease):

    disease_lower = str(disease).lower()

    for keyword, specialist in SPECIALIST_MAP.items():

        if keyword in disease_lower:
            return specialist

    return "General Physician"


# ================================================================
# 10. MODEL INFERENCE
# ================================================================

@torch.inference_mode()
def run_inference(
    clean_text,
    img_tensor,
    top_k=3
):

    if not is_model_ready():
        raise RuntimeError(
            "The model or required artifacts are unavailable."
        )

    tfidf_vector = vectorizer.transform(
        [clean_text]
    ).toarray().astype(np.float32)

    if tfidf_vector.shape[1] != int(
        model_config["tfidf_dim"]
    ):
        raise ValueError(
            "Unexpected TF-IDF feature dimension."
        )

    text_tensor = torch.from_numpy(
        tfidf_vector
    ).to(device)

    image_tensor = img_tensor.to(device)

    logits = model(
        image_tensor,
        text_tensor
    )

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    k = min(
        int(top_k),
        probabilities.shape[0]
    )

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=k
    )

    results = []

    for probability, index in zip(
        top_probabilities,
        top_indices
    ):

        disease = encoder.inverse_transform(
            [index.item()]
        )[0]

        results.append((
            str(disease).replace("_", " ").title(),
            round(
                float(probability.item()) * 100,
                2
            )
        ))

    return results


# ================================================================
# 11. TEMPLATE HELPERS
# ================================================================

def get_symptom_list():

    return [
        str(column)
        .replace("_", " ")
        .title()
        for column in symptom_cols[:80]
    ]


def render_dashboard_error(
    message,
    status_code=400
):

    return render_template(
        "index.html",
        error=message,
        symptom_list=get_symptom_list()
    ), status_code


# ================================================================
# 12. ROUTES
# ================================================================

@app.route("/")
def home():

    # Use the existing index.html.
    # No landing.html file is required.
    return redirect(
        url_for("dashboard")
    )


@app.route("/dashboard")
def dashboard():

    # The dashboard remains accessible even if model
    # artifacts are missing, so the UI can still be viewed.
    return render_template(
        "index.html",
        symptom_list=get_symptom_list(),
        model_ready=is_model_ready(),
        artifact_errors=artifact_errors
    )


@app.route(
    "/predict",
    methods=["GET", "POST"]
)
def predict():

    if request.method == "GET":
        return redirect(
            url_for("dashboard")
        )

    if not is_model_ready():

        return render_dashboard_error(
            "The AI model is not ready. "
            "Please check the model artifacts.",
            503
        )

    user_input = request.form.get(
        "symptoms",
        ""
    ).strip()

    image_file = request.files.get(
        "medical_image"
    )

    if not user_input or len(user_input) < 3:

        return render_dashboard_error(
            "Please describe your symptoms in more detail."
        )

    if len(user_input) > MAX_SYMPTOM_LENGTH:

        return render_dashboard_error(
            "Your description is too long. "
            "Please use fewer than 5,000 characters."
        )

    clean_text, detected = parse_symptoms(
        user_input
    )

    image_used = False
    image_name = None

    # Preserves compatibility with the existing model.
    # A zero image is not equivalent to a trained
    # missing-modality mechanism.
    img_tensor = get_zero_image()

    if image_file and image_file.filename:

        original_filename = image_file.filename

        if not allowed_file(original_filename):

            return render_dashboard_error(
                "Unsupported image format. "
                "Use JPG, JPEG, PNG, BMP or WEBP."
            )

        try:

            img_tensor = preprocess_image(
                image_file
            )

            image_used = True

            image_name = secure_filename(
                original_filename
            )

        except ValueError as error:

            return render_dashboard_error(
                str(error)
            )

    try:

        top3 = run_inference(
            clean_text,
            img_tensor,
            top_k=3
        )

        if not top3:
            raise RuntimeError(
                "The model returned no predictions."
            )

    except Exception:

        log.exception(
            "Prediction failed."
        )

        return render_dashboard_error(
            "Model analysis failed. "
            "Please check the model configuration.",
            500
        )

    emergency = check_emergency(
        user_input
    )

    specialist = recommend_specialist(
        top3[0][0]
    )

    log.info(
        "Prediction completed. "
        "Top result: %s | Image used: %s",
        top3[0][0],
        image_used
    )

    return render_template(
        "result.html",

        top3=top3,

        specialist=specialist,

        emergency=emergency,

        detected_symptoms=detected,

        image_used=image_used,

        image_name=image_name,

        user_input=user_input,

        confidence_level="Uncalibrated model score",

        num_diseases=len(encoder.classes_),

        medical_disclaimer=(
            "This is an experimental AI demonstration, "
            "not a medical diagnosis. Model scores are "
            "not clinically calibrated probabilities. "
            "Do not use these results to make medical "
            "decisions. Consult a qualified healthcare "
            "professional for medical advice."
        )
    )


# ================================================================
# 13. HEALTH CHECK
# ================================================================

@app.route("/health")
def health():

    gpu_info = {}

    if torch.cuda.is_available():

        properties = (
            torch.cuda.get_device_properties(0)
        )

        gpu_info = {

            "gpu_name": (
                torch.cuda.get_device_name(0)
            ),

            "vram_total_gb": round(
                properties.total_memory / 1e9,
                2
            ),

            "vram_allocated_gb": round(
                torch.cuda.memory_allocated() / 1e9,
                2
            )
        }

    ready = is_model_ready()

    status = {

        "application": "Medical Diagnose",

        "status": (
            "ok" if ready else "degraded"
        ),

        "device": str(device),

        "model_loaded": model is not None,

        "encoder_loaded": encoder is not None,

        "vectorizer_loaded": vectorizer is not None,

        "symptom_columns": len(symptom_cols),

        "disease_classes": (
            len(encoder.classes_)
            if encoder is not None
            else 0
        ),

        "artifact_errors": artifact_errors,

        "image_upload_enabled": True,

        "prediction_available": ready,

        **gpu_info
    }

    return jsonify(status), (
        200 if ready else 503
    )


# ================================================================
# 14. ERROR HANDLERS
# ================================================================

@app.errorhandler(413)
def file_too_large(error):

    return render_dashboard_error(
        f"Uploaded file exceeds the "
        f"{MAX_FILE_SIZE_MB} MB limit.",
        413
    )


@app.errorhandler(404)
def not_found(error):

    return redirect(
        url_for("home")
    )


@app.errorhandler(500)
def server_error(error):

    log.exception(
        "Internal server error."
    )

    return render_dashboard_error(
        "An internal server error occurred. "
        "Please try again.",
        500
    )


# ================================================================
# 15. APPLICATION ENTRY POINT
# ================================================================

if __name__ == "__main__":

    log.info("=" * 60)

    log.info(
        "MEDICAL DIAGNOSE — SERVER STARTING"
    )

    log.info("=" * 60)

    log.info(
        "PyTorch version: %s",
        torch.__version__
    )

    log.info(
        "Inference device: %s",
        device
    )

    log.info(
        "Model ready: %s",
        is_model_ready()
    )

    log.info(
        "Disease classes: %d",
        len(encoder.classes_)
        if encoder is not None
        else 0
    )

    log.info(
        "Symptom columns: %d",
        len(symptom_cols)
    )

    log.info(
        "Homepage: http://127.0.0.1:5000"
    )

    log.info(
        "Dashboard: http://127.0.0.1:5000/dashboard"
    )

    log.info(
        "Health: http://127.0.0.1:5000/health"
    )

    if artifact_errors:
        log.error(
            "Artifact loading errors: %s",
            artifact_errors
        )

    log.info("=" * 60)

    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        threaded=True
    )
