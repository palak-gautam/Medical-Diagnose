
"""
Medical Diagnose — Flask Inference Server
==========================================
Multimodal Medical AI Research Prototype
CNN + NLP + PEPA | PyTorch | Flask

ROUTES
------
GET  /          Landing page
GET  /dashboard Diagnosis workspace
POST /predict   Model inference
GET  /predict   Redirect to dashboard
GET  /health    Model and device status

MODEL
-----
CNN: EfficientNetB0
NLP: TF-IDF + Dense Encoder
Fusion: Patient-Evidence-Prior Attention (PEPA)
Output: Ranked disease predictions

Authors:
Palak Gautam
Guide: Dr. Madhuri Sharma
SRM IST Delhi-NCR Campus
"""

import os
import re
import io
import csv
import pickle
import logging

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import Image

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
# LOGGING
# ================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

log = logging.getLogger(__name__)


# ================================================================
# PATH CONFIGURATION
# ================================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
UPLOAD_DIR = os.path.join(
    BASE_DIR, "webapp", "static", "uploads"
)
TEMPLATES_DIR = os.path.join(
    BASE_DIR, "webapp", "templates"
)
STATIC_DIR = os.path.join(
    BASE_DIR, "webapp", "static"
)
RESULTS_DIR = os.path.join(BASE_DIR, "results")

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "bmp", "webp"
}

MAX_FILE_SIZE_MB = 16
IMG_SIZE = (224, 224)

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ================================================================
# FLASK APPLICATION
# ================================================================

app = Flask(
    __name__,
    template_folder=TEMPLATES_DIR,
    static_folder=STATIC_DIR
)

app.config["MAX_CONTENT_LENGTH"] = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    os.urandom(24).hex()
)


# ================================================================
# MODEL EVALUATION METRICS
# ================================================================

def load_homepage_accuracy(
    default_top1="87.0",
    default_top3="97.14"
):
    """
    Load Top-1 and Top-3 evaluation metrics
    from the A7 experiment in the results CSV.
    """

    csv_path = os.path.join(
        RESULTS_DIR,
        "ablation_results.csv"
    )

    if not os.path.exists(csv_path):
        return default_top1, default_top3

    try:
        with open(
            csv_path,
            "r",
            encoding="utf-8"
        ) as file:

            rows = list(csv.DictReader(file))

        if not rows:
            return default_top1, default_top3

        selected = next(
            (
                row for row in rows
                if str(
                    row.get("variant", "")
                ).strip().upper() == "A7"
            ),
            None
        )

        if selected is None:
            return default_top1, default_top3

        top1 = f"{float(selected['top1']):.2f}"
        top3 = f"{float(selected['top3']):.2f}"

        return top1, top3

    except Exception as error:
        log.warning(
            "Could not load evaluation metrics: %s",
            error
        )

        return default_top1, default_top3


HOME_TOP1, HOME_TOP3 = load_homepage_accuracy()


@app.context_processor
def inject_homepage_metrics():
    """Make evaluation metrics available to templates."""

    return {
        "top1_accuracy": HOME_TOP1,
        "top3_accuracy": HOME_TOP3
    }


# ================================================================
# DEVICE CONFIGURATION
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

    log.info(
        "VRAM: %.1f GB",
        torch.cuda.get_device_properties(
            0
        ).total_memory / 1e9
    )

    torch.backends.cudnn.benchmark = True


# ================================================================
# MODEL ARCHITECTURE
# Must match the training notebook.
# ================================================================

class NLPEncoder(nn.Module):

    def __init__(
        self,
        input_dim=500,
        embed_dim=128
    ):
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

    def __init__(
        self,
        embed_dim=128,
        freeze_base=True
    ):
        super().__init__()

        base = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )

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
# LOAD MODEL ARTIFACTS
# ================================================================

log.info("Loading model artifacts...")

# Model configuration

try:
    with open(
        os.path.join(
            ARTIFACTS_DIR,
            "model_config.pkl"
        ),
        "rb"
    ) as file:

        model_config = pickle.load(file)

    log.info(
        "Model configuration loaded: %s",
        model_config
    )

except Exception as error:

    log.error(
        "Model configuration unavailable: %s",
        error
    )

    model_config = {
        "num_classes": 100,
        "tfidf_dim": 500,
        "embed_dim": 128,
        "use_dropout": True
    }


# Load trained model

model = None

try:

    model = MedAIPipeline(
        num_classes=model_config["num_classes"],
        tfidf_dim=model_config["tfidf_dim"],
        embed_dim=model_config["embed_dim"],
        use_dropout=model_config["use_dropout"]
    ).to(device)

    weights_path = os.path.join(
        ARTIFACTS_DIR,
        "model_best.pth"
    )

    state = torch.load(
        weights_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    log.info(
        "Trained model loaded successfully on %s",
        device
    )

except Exception as error:

    log.error(
        "Model loading failed: %s",
        error
    )

    model = None


# Load label encoder

encoder = None

try:

    with open(
        os.path.join(
            ARTIFACTS_DIR,
            "encoder.pkl"
        ),
        "rb"
    ) as file:

        encoder = pickle.load(file)

    log.info(
        "Encoder loaded: %d classes",
        len(encoder.classes_)
    )

except Exception as error:

    log.error(
        "Encoder loading failed: %s",
        error
    )


# Load TF-IDF vectorizer

vectorizer = None

try:

    with open(
        os.path.join(
            ARTIFACTS_DIR,
            "vectorizer.pkl"
        ),
        "rb"
    ) as file:

        vectorizer = pickle.load(file)

    log.info("TF-IDF vectorizer loaded")

except Exception as error:

    log.error(
        "Vectorizer loading failed: %s",
        error
    )


# Load symptom columns

symptom_cols = []

try:

    with open(
        os.path.join(
            ARTIFACTS_DIR,
            "symptom_cols.pkl"
        ),
        "rb"
    ) as file:

        symptom_cols = pickle.load(file)

    log.info(
        "Symptom columns loaded: %d",
        len(symptom_cols)
    )

except Exception as error:

    log.warning(
        "Symptom columns unavailable: %s",
        error
    )


# ================================================================
# IMAGE PREPROCESSING
# ================================================================

IMG_TRANSFORM = transforms.Compose([

    transforms.Resize(IMG_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


def preprocess_image(file_storage):
    """
    Convert uploaded image into a normalized
    PyTorch tensor of shape (1, 3, 224, 224).
    """

    try:

        img_bytes = file_storage.read()

        image = Image.open(
            io.BytesIO(img_bytes)
        ).convert("RGB")

        tensor = IMG_TRANSFORM(
            image
        ).unsqueeze(0)

        return tensor

    except Exception as error:

        log.warning(
            "Image preprocessing failed: %s",
            error
        )

        raise ValueError(
            "The uploaded image could not be processed."
        ) from error


def get_zero_image():
    """Return the existing text-only input tensor."""

    return torch.zeros(
        1,
        3,
        *IMG_SIZE
    )


# ================================================================
# SYMPTOM ALIAS DICTIONARY
# ================================================================

ALIASES = {

    "shortness of breath": [
        "breathless", "cant breathe",
        "difficulty breathing",
        "breathing problem",
        "out of breath", "dyspnea"
    ],

    "cough": [
        "dry cough", "wet cough",
        "persistent cough", "coughing"
    ],

    "breathing fast": [
        "rapid breathing",
        "fast breathing",
        "hyperventilation"
    ],

    "chest tightness": [
        "tight chest",
        "pressure in chest",
        "chest heaviness"
    ],

    "headache": [
        "head pain", "head ache",
        "migraine", "head hurts",
        "head is pounding"
    ],

    "sharp chest pain": [
        "chest pain", "chest ache",
        "heart pain", "angina",
        "stabbing chest"
    ],

    "abdominal pain": [
        "stomach pain", "belly pain",
        "tummy ache", "stomach ache",
        "gut pain", "stomach cramps"
    ],

    "back pain": [
        "lower back pain", "spine pain",
        "backache", "back hurts"
    ],

    "joint pain": [
        "joint ache", "arthralgia",
        "bone pain", "joints hurt"
    ],

    "sore throat": [
        "throat pain", "pharyngitis",
        "throat hurts"
    ],

    "dizziness": [
        "dizzy", "lightheaded",
        "giddy", "vertigo", "spinning"
    ],

    "seizures": [
        "seizure", "convulsions",
        "fits", "epileptic attack"
    ],

    "disturbance of memory": [
        "memory loss", "forgetful",
        "cant remember", "forget things",
        "poor memory"
    ],

    "focal weakness": [
        "arm weakness", "leg weakness",
        "face drooping", "limb weakness",
        "one side weakness"
    ],

    "slurring words": [
        "slurred speech",
        "cant speak properly",
        "garbled speech"
    ],

    "difficulty speaking": [
        "speech difficulty",
        "trouble speaking",
        "aphasia", "cant talk"
    ],

    "abnormal involuntary movements": [
        "tremors", "trembling",
        "uncontrolled movements",
        "twitching", "shaking"
    ],

    "insomnia": [
        "cant sleep", "sleep problems",
        "sleeplessness", "trouble sleeping"
    ],

    "fever": [
        "high temperature", "high temp",
        "pyrexia", "hot body",
        "febrile", "feverish"
    ],

    "fatigue": [
        "tired", "tiredness",
        "exhaustion", "lethargy",
        "no energy", "worn out",
        "always tired"
    ],

    "weakness": [
        "weak", "no strength",
        "body weakness", "feeling weak"
    ],

    "decreased appetite": [
        "loss of appetite", "not hungry",
        "no appetite", "not eating",
        "anorexia"
    ],

    "nausea": [
        "feel sick", "queasy",
        "nauseated", "sick to stomach"
    ],

    "vomiting": [
        "throwing up", "puking",
        "being sick", "retching"
    ],

    "diarrhea": [
        "loose stools", "watery stool",
        "loose motions", "diarrhoea"
    ],

    "depression": [
        "depressed", "feeling low",
        "sadness", "hopeless",
        "no motivation", "feeling down"
    ],

    "anxiety and nervousness": [
        "anxious", "nervous",
        "nervousness", "panic",
        "worried", "on edge", "restless"
    ],

    "rash": [
        "skin rash", "hives",
        "itchy skin", "eruption",
        "red spots", "skin spots", "breakout"
    ],

    "itching of skin": [
        "itching", "itchy",
        "skin itching", "pruritus"
    ],

    "blurred vision": [
        "blurry vision", "vision problems",
        "cant see clearly",
        "fuzzy vision", "double vision"
    ],

    "hoarse voice": [
        "hoarseness", "raspy voice",
        "voice change", "lost voice",
        "husky voice"
    ],

    "nasal congestion": [
        "blocked nose", "stuffy nose",
        "runny nose", "sneezing"
    ],

    "palpitations": [
        "heart racing", "heart fluttering",
        "fast heartbeat", "heart pounding",
        "heart skipping"
    ],

    "irregular heartbeat": [
        "arrhythmia", "heart irregularity",
        "uneven heartbeat"
    ]

}


# ================================================================
# EMERGENCY KEYWORDS
# ================================================================

EMERGENCY_KEYWORDS = [

    "chest pain",
    "sharp chest pain",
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
    "numbness in face",

    "seizure",
    "convulsion",
    "fitting",

    "throat closing",
    "anaphylaxis"

]


# ================================================================
# SPECIALIST RECOMMENDATION MAP
# ================================================================

SPECIALIST_MAP = {

    "heart": "Cardiologist",
    "cardiac": "Cardiologist",
    "arrhythmia": "Cardiologist",
    "angina": "Cardiologist",

    "asthma": "Pulmonologist",
    "lung": "Pulmonologist",
    "pneumonia": "Pulmonologist",
    "bronchitis": "Pulmonologist",
    "pulmonary": "Pulmonologist",
    "tuberculosis": "Pulmonologist",
    "covid": "Pulmonologist",
    "emphysema": "Pulmonologist",

    "brain": "Neurologist",
    "neurol": "Neurologist",
    "migraine": "Neurologist",
    "epilepsy": "Neurologist",
    "seizure": "Neurologist",
    "stroke": "Neurologist",
    "parkinson": "Neurologist",
    "alzheimer": "Neurologist",
    "dementia": "Neurologist",
    "meningioma": "Neurologist",

    "depression": "Psychiatrist",
    "anxiety": "Psychiatrist",
    "bipolar": "Psychiatrist",
    "schizophrenia": "Psychiatrist",
    "panic": "Psychiatrist",
    "psychosis": "Psychiatrist",
    "ptsd": "Psychiatrist",
    "insomnia": "Psychiatrist",

    "gastro": "Gastroenterologist",
    "liver": "Gastroenterologist",
    "stomach": "Gastroenterologist",
    "colon": "Gastroenterologist",
    "hepatitis": "Gastroenterologist",
    "cirrhosis": "Gastroenterologist",

    "diabetes": "Endocrinologist",
    "thyroid": "Endocrinologist",
    "hormone": "Endocrinologist",
    "adrenal": "Endocrinologist",
    "hypoglycemia": "Endocrinologist",

    "skin": "Dermatologist",
    "dermat": "Dermatologist",
    "eczema": "Dermatologist",
    "psoriasis": "Dermatologist",
    "melanoma": "Dermatologist",
    "acne": "Dermatologist",

    "kidney": "Nephrologist",
    "renal": "Nephrologist",

    "cystitis": "Urologist",
    "bladder": "Urologist",
    "urinary": "Urologist",
    "prostate": "Urologist",

    "eye": "Ophthalmologist",
    "vision": "Ophthalmologist",
    "cataract": "Ophthalmologist",
    "glaucoma": "Ophthalmologist",
    "retinopathy": "Ophthalmologist",

    "joint": "Rheumatologist",
    "arthritis": "Rheumatologist",
    "fibromyalgia": "Rheumatologist",
    "lupus": "Rheumatologist",

    "fracture": "Orthopaedic Surgeon",
    "bone": "Orthopaedic Surgeon",
    "spondyl": "Orthopaedic Surgeon",

    "cancer": "Oncologist",
    "tumor": "Oncologist",
    "lymphoma": "Oncologist",
    "leukemia": "Oncologist",

    "vaginal": "Gynaecologist",
    "uterine": "Gynaecologist",
    "ovarian": "Gynaecologist",
    "menstrual": "Gynaecologist",

    "pregnancy": "Obstetrician",
    "endometri": "Gynaecologist",

    "malaria": "Infectious Disease Specialist",
    "typhoid": "Infectious Disease Specialist",
    "sepsis": "Infectious Disease Specialist",

    "throat": "ENT Specialist",
    "sinus": "ENT Specialist",
    "nasal": "ENT Specialist",
    "tonsil": "ENT Specialist",

    "hemorrhage": "Emergency Medicine",
    "poisoning": "Emergency Medicine"

}


# ================================================================
# HELPER FUNCTIONS
# ================================================================

def is_model_ready():
    """Check whether required inference artifacts are loaded."""

    return all([
        model is not None,
        encoder is not None,
        vectorizer is not None
    ])


def allowed_file(filename):
    """Validate uploaded image extension."""

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def recommend_specialist(disease):
    """Return a keyword-based specialist suggestion."""

    disease_lower = disease.lower()

    for keyword, specialist in SPECIALIST_MAP.items():

        if keyword in disease_lower:
            return specialist

    return "General Physician"


def check_emergency(text):
    """
    Check for configured emergency keywords.

    This is a limited keyword-based warning,
    not a clinical triage system.
    """

    text_lower = text.lower()

    return any(
        keyword in text_lower
        for keyword in EMERGENCY_KEYWORDS
    )


def parse_symptoms(user_input):
    """
    Normalize symptom text and detect known symptoms.

    Returns:
        clean_text
        detected_symptoms
    """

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
            column.replace("_", " ")
            .lower()
            .strip()
        )

        if column_clean in clean:

            detected.append(
                column.replace("_", " ").title()
            )

            continue

        for alias in ALIASES.get(
            column_clean,
            []
        ):

            if alias in clean:

                detected.append(
                    column.replace("_", " ").title()
                )

                break

    return clean, list(set(detected))


# ================================================================
# MODEL INFERENCE
# ================================================================

@torch.no_grad()
def run_inference(
    clean_text,
    img_tensor,
    top_k=3
):
    """
    Execute TF-IDF, CNN, NLP, PEPA and classification.

    Returns:
        List of (disease_name, confidence_percentage).
    """

    if not is_model_ready():
        raise RuntimeError(
            "Required model artifacts are unavailable."
        )

    # TF-IDF representation

    tfidf_vector = vectorizer.transform(
        [clean_text]
    ).toarray().astype(np.float32)

    text_tensor = torch.tensor(
        tfidf_vector,
        dtype=torch.float32
    ).to(device)

    image_tensor = img_tensor.to(device)

    # Forward pass

    logits = model(
        image_tensor,
        text_tensor
    )

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    # Top-K predictions

    k = min(
        top_k,
        probabilities.shape[0]
    )

    top_probabilities, top_indices = (
        torch.topk(
            probabilities,
            k=k
        )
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
            disease.title(),
            round(
                probability.item() * 100,
                2
            )
        ))

    return results


# ================================================================
# ROUTES
# ================================================================

@app.route("/")
def home():
    """Render the public landing page."""

    return render_template("landing.html")


@app.route("/dashboard")
def dashboard():
    """Render the diagnosis workspace."""

    chip_list = [
        column.replace("_", " ").title()
        for column in symptom_cols[:80]
    ]

    if not is_model_ready():

        return render_template(
            "index.html",
            error=(
                "The model is not currently available. "
                "Please check the model artifacts."
            ),
            symptom_list=chip_list
        ), 503

    return render_template(
        "index.html",
        symptom_list=chip_list
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Handle diagnosis form submission and inference."""

    chip_list = [
        column.replace("_", " ").title()
        for column in symptom_cols[:80]
    ]

    # GET requests return to the dashboard.

    if request.method == "GET":

        return redirect(
            url_for("dashboard")
        )

    # Validate model availability.

    if not is_model_ready():

        return render_template(
            "index.html",
            error=(
                "Model not ready. "
                "Please contact the administrator."
            ),
            symptom_list=chip_list
        ), 503

    # Read form data.

    user_input = request.form.get(
        "symptoms",
        ""
    ).strip()

    image_file = request.files.get(
        "medical_image"
    )

    # Validate symptom description.

    if not user_input or len(user_input) < 3:

        return render_template(
            "index.html",
            error=(
                "Please describe your symptoms "
                "in more detail."
            ),
            symptom_list=chip_list
        ), 400

    # Parse symptoms.

    clean_text, detected = parse_symptoms(
        user_input
    )

    log.info(
        "Symptoms parsed: %s | Matched: %d",
        user_input[:60],
        len(detected)
    )

    # Initialize image input.

    image_used = False
    image_name = None

    img_tensor = get_zero_image()

    # Process uploaded image.

    if image_file and image_file.filename:

        if not allowed_file(image_file.filename):

            return render_template(
                "index.html",
                error=(
                    "Unsupported image format. "
                    "Use JPG, JPEG, PNG, BMP or WEBP."
                ),
                symptom_list=chip_list
            ), 400

        try:

            img_tensor = preprocess_image(
                image_file
            )

            image_used = True

            image_name = secure_filename(
                image_file.filename
            )

            log.info(
                "Image processed: %s",
                image_name
            )

        except ValueError:

            return render_template(
                "index.html",
                error=(
                    "The uploaded image could not be "
                    "processed. Please try another image."
                ),
                symptom_list=chip_list
            ), 400

    # Execute model inference.

    try:

        top3 = run_inference(
            clean_text,
            img_tensor,
            top_k=3
        )

        log.info(
            "Prediction: %s (%s%%) | Image used: %s",
            top3[0][0],
            top3[0][1],
            image_used
        )

    except Exception:

        log.exception(
            "Model inference failed."
        )

        return render_template(
            "index.html",
            error=(
                "Model analysis failed. "
                "Please try again."
            ),
            symptom_list=chip_list
        ), 500

    # Post-processing.

    is_emergency = check_emergency(
        user_input
    )

    specialist = recommend_specialist(
        top3[0][0]
    )

    top1_confidence = top3[0][1]

    if top1_confidence >= 60:
        confidence_level = "High"

    elif top1_confidence >= 30:
        confidence_level = "Moderate"

    else:
        confidence_level = "Low"

    # Render results.

    return render_template(
        "result.html",

        top3=top3,

        specialist=specialist,

        emergency=is_emergency,

        detected_symptoms=detected,

        image_used=image_used,

        image_name=image_name,

        user_input=user_input,

        confidence_level=confidence_level,

        num_diseases=(
            len(encoder.classes_)
            if encoder is not None
            else 0
        )
    )


@app.route("/health")
def health():
    """Return model, artifact and device status."""

    gpu_info = {}

    if torch.cuda.is_available():

        gpu_info = {

            "gpu_name": torch.cuda.get_device_name(0),

            "vram_total": (
                f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            ),

            "vram_used": (
                f"{torch.cuda.memory_allocated() / 1e9:.2f} GB"
            )

        }

    status = {

        "status": (
            "ok"
            if is_model_ready()
            else "degraded"
        ),

        "device": str(device),

        "model_loaded": model is not None,

        "encoder_loaded": encoder is not None,

        "vectorizer_loaded": vectorizer is not None,

        "symptom_cols": len(symptom_cols),

        "disease_classes": (
            len(encoder.classes_)
            if encoder is not None
            else 0
        ),

        **gpu_info

    }

    return jsonify(status), (
        200 if is_model_ready() else 503
    )


# ================================================================
# ERROR HANDLERS
# ================================================================

@app.errorhandler(413)
def file_too_large(error):
    """Handle uploads exceeding the configured size."""

    chip_list = [
        column.replace("_", " ").title()
        for column in symptom_cols[:80]
    ]

    return render_template(
        "index.html",
        error=(
            f"Image too large. "
            f"Maximum size is {MAX_FILE_SIZE_MB} MB."
        ),
        symptom_list=chip_list
    ), 413


@app.errorhandler(404)
def not_found(error):
    """Redirect unknown pages to the landing page."""

    return redirect(
        url_for("home")
    )


@app.errorhandler(500)
def server_error(error):
    """Render a controlled server error page."""

    chip_list = [
        column.replace("_", " ").title()
        for column in symptom_cols[:80]
    ]

    return render_template(
        "index.html",
        error=(
            "An internal error occurred. "
            "Please try again."
        ),
        symptom_list=chip_list
    ), 500


# ================================================================
# APPLICATION ENTRY POINT
# ================================================================

if __name__ == "__main__":

    log.info("=" * 58)

    log.info(
        "Medical Diagnose — Flask Server Starting"
    )

    log.info("=" * 58)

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
        "Landing page: http://127.0.0.1:5000"
    )

    log.info(
        "Dashboard: http://127.0.0.1:5000/dashboard"
    )

    log.info("=" * 58)

    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        threaded=True
    )
