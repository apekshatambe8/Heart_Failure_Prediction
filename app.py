"""
CardioScope - Heart disease risk prediction web application.

Serves a scikit-learn KNeighborsClassifier (model.pickle) behind a Flask
JSON API with a responsive single-page frontend.

Local run:    python app.py
Production:   gunicorn app:app   (Render sets $PORT)

Feature encoding (inferred from the pickled model's training data; this is the
alphabetical LabelEncoder scheme used with the public Heart Failure Prediction
dataset):
    Sex            F=0, M=1
    ChestPainType  ASY=0, ATA=1, NAP=2, TA=3
    RestingECG     LVH=0, Normal=1, ST=2
    ExerciseAngina N=0, Y=1
    ST_Slope       Down=0, Flat=1, Up=2
    Target         1 = heart disease, 0 = normal
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, request

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "model.pickle"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cardioscope")

# The model is fitted on a plain numpy-like layout; we always pass arrays in
# this exact column order, so the "no feature names" warning is just noise.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# --------------------------------------------------------------------------- #
# Feature schema - single source of truth for validation AND the frontend form
# --------------------------------------------------------------------------- #
FEATURES = [
    {
        "key": "Age", "label": "Age", "type": "number", "group": "Profile",
        "min": 18, "max": 90, "step": 1, "default": 54, "unit": "years",
        "hint": "Patient age in years.",
    },
    {
        "key": "Sex", "label": "Sex", "type": "choice", "group": "Profile",
        "default": 1,
        "options": [{"value": 0, "label": "Female"}, {"value": 1, "label": "Male"}],
    },
    {
        "key": "ChestPainType", "label": "Chest pain type", "type": "choice",
        "group": "Symptoms", "default": 0,
        "hint": "ASY = asymptomatic, ATA = atypical angina, NAP = non-anginal pain, TA = typical angina.",
        "options": [
            {"value": 0, "label": "Asymptomatic"},
            {"value": 1, "label": "Atypical angina"},
            {"value": 2, "label": "Non-anginal"},
            {"value": 3, "label": "Typical angina"},
        ],
    },
    {
        "key": "ExerciseAngina", "label": "Exercise-induced angina", "type": "choice",
        "group": "Symptoms", "default": 0,
        "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
    },
    {
        "key": "RestingBP", "label": "Resting blood pressure", "type": "number",
        "group": "Vitals & labs", "min": 80, "max": 220, "step": 1, "default": 130,
        "unit": "mm Hg", "hint": "Systolic pressure at rest.",
    },
    {
        "key": "Cholesterol", "label": "Serum cholesterol", "type": "number",
        "group": "Vitals & labs", "min": 80, "max": 603, "step": 1, "default": 220,
        "unit": "mg/dL", "missing_value": 0,
        "hint": "The training data stores unmeasured cholesterol as 0.",
    },
    {
        "key": "FastingBS", "label": "Fasting blood sugar > 120 mg/dL", "type": "choice",
        "group": "Vitals & labs", "default": 0,
        "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
    },
    {
        "key": "RestingECG", "label": "Resting ECG", "type": "choice",
        "group": "Cardiac tests", "default": 1,
        "hint": "Normal, ST-T wave abnormality, or probable left ventricular hypertrophy.",
        "options": [
            {"value": 1, "label": "Normal"},
            {"value": 2, "label": "ST-T abnormality"},
            {"value": 0, "label": "LV hypertrophy"},
        ],
    },
    {
        "key": "MaxHR", "label": "Maximum heart rate", "type": "number",
        "group": "Cardiac tests", "min": 60, "max": 202, "step": 1, "default": 140,
        "unit": "bpm", "hint": "Highest heart rate achieved during exercise.",
    },
    {
        "key": "Oldpeak", "label": "ST depression (Oldpeak)", "type": "number",
        "group": "Cardiac tests", "min": -3, "max": 7, "step": 0.1, "default": 0.5,
        "unit": "mm", "hint": "ST depression induced by exercise relative to rest.",
    },
    {
        "key": "ST_Slope", "label": "ST slope", "type": "choice",
        "group": "Cardiac tests", "default": 2,
        "hint": "Slope of the peak-exercise ST segment.",
        "options": [
            {"value": 2, "label": "Upsloping"},
            {"value": 1, "label": "Flat"},
            {"value": 0, "label": "Downsloping"},
        ],
    },
]
FEATURE_BY_KEY = {f["key"]: f for f in FEATURES}
# Column order the model was trained on. This is deliberately separate from the
# order of FEATURES above, which is just the on-screen grouping.
FEATURE_KEYS = [
    "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
]
assert sorted(FEATURE_KEYS) == sorted(FEATURE_BY_KEY), "schema / model column mismatch"

# Hard validation limits (wider than the slider ranges so API users can send
# unusual but physiologically possible values).
HARD_LIMITS = {
    "Age": (1, 120),
    "RestingBP": (0, 300),
    "Cholesterol": (0, 800),
    "MaxHR": (30, 260),
    "Oldpeak": (-6, 10),
}

# Short labels for the "similar patients" table.
SHORT_LABELS = {
    "Sex": {0: "F", 1: "M"},
    "ChestPainType": {0: "ASY", 1: "ATA", 2: "NAP", 3: "TA"},
    "RestingECG": {0: "LVH", 1: "Normal", 2: "ST"},
    "ExerciseAngina": {0: "No", 1: "Yes"},
    "ST_Slope": {0: "Down", 1: "Flat", 2: "Up"},
    "FastingBS": {0: "No", 1: "Yes"},
}


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Place model.pickle next to app.py "
            "or set the MODEL_PATH environment variable."
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with open(path, "rb") as fh:
            mdl = pickle.load(fh)
    for w in caught:
        log.warning("While loading model: %s", w.message)

    if not (hasattr(mdl, "predict") and hasattr(mdl, "predict_proba")):
        raise TypeError(f"Loaded object {type(mdl)!r} is not a probabilistic classifier.")

    names = getattr(mdl, "feature_names_in_", None)
    if names is not None and list(names) != FEATURE_KEYS:
        raise ValueError(
            f"Model expects features {list(names)}, but app is configured for {FEATURE_KEYS}."
        )
    n_in = getattr(mdl, "n_features_in_", len(FEATURE_KEYS))
    if n_in != len(FEATURE_KEYS):
        raise ValueError(f"Model expects {n_in} features, app provides {len(FEATURE_KEYS)}.")
    return mdl


MODEL = load_model(MODEL_PATH)
CLASSES = list(MODEL.classes_)
POS_IDX = CLASSES.index(1)  # column of P(heart disease)
TRAIN_X = getattr(MODEL, "_fit_X", None)  # used only for the neighbour explorer
TRAIN_Y = getattr(MODEL, "_y", None)
log.info("Loaded %s from %s", type(MODEL).__name__, MODEL_PATH)


# --------------------------------------------------------------------------- #
# Validation + prediction helpers
# --------------------------------------------------------------------------- #
class ValidationError(ValueError):
    def __init__(self, errors: dict[str, str]):
        super().__init__("Invalid input")
        self.errors = errors


def parse_inputs(payload) -> np.ndarray:
    """Validate a JSON payload and return a (1, n_features) float array."""
    if not isinstance(payload, dict):
        raise ValidationError({"_": "Request body must be a JSON object."})
    errors, row = {}, []
    for key in FEATURE_KEYS:  # model column order
        feat = FEATURE_BY_KEY[key]
        if key not in payload:
            errors[key] = "Missing value."
            continue
        raw = payload[key]
        if isinstance(raw, bool) or raw is None or raw == "":
            errors[key] = "Must be a number."
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors[key] = "Must be a number."
            continue
        if not np.isfinite(val):
            errors[key] = "Must be a finite number."
            continue
        if feat["type"] == "choice":
            allowed = {o["value"] for o in feat["options"]}
            if val not in allowed:
                errors[key] = f"Must be one of {sorted(allowed)}."
                continue
        else:
            lo, hi = HARD_LIMITS[key]
            if not lo <= val <= hi:
                errors[key] = f"Must be between {lo} and {hi}."
                continue
        row.append(val)
    if errors:
        raise ValidationError(errors)
    return np.asarray([row], dtype=float)


def risk_band(p: float) -> str:
    if p < 0.4:
        return "low"
    if p < 0.6:
        return "moderate"
    return "high"


def nearest_neighbors(x: np.ndarray) -> list[dict]:
    if TRAIN_X is None or TRAIN_Y is None:
        return []
    dist, idx = MODEL.kneighbors(x)
    X = np.asarray(TRAIN_X)
    out = []
    for d, i in zip(dist[0], idx[0]):
        r = dict(zip(FEATURE_KEYS, X[i]))
        out.append({
            "distance": round(float(d), 2),
            "outcome": int(CLASSES[int(TRAIN_Y[i])]) if np.ndim(TRAIN_Y) == 1 else None,
            "Age": int(r["Age"]),
            "Sex": SHORT_LABELS["Sex"][int(r["Sex"])],
            "ChestPainType": SHORT_LABELS["ChestPainType"][int(r["ChestPainType"])],
            "RestingBP": int(r["RestingBP"]),
            "Cholesterol": int(r["Cholesterol"]),
            "MaxHR": int(r["MaxHR"]),
            "ST_Slope": SHORT_LABELS["ST_Slope"][int(r["ST_Slope"])],
        })
    return out


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
app.json.sort_keys = False


@app.after_request
def add_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(ValidationError)
def handle_validation(err: ValidationError):
    return jsonify(error="Please check the highlighted inputs.", fields=err.errors), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Request too large."), 413


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="Not found."), 404


@app.errorhandler(Exception)
def handle_unexpected(err):
    from werkzeug.exceptions import HTTPException

    if isinstance(err, HTTPException):
        return jsonify(error=err.description), err.code
    log.exception("Unhandled error")
    return jsonify(error="Internal server error."), 500


@app.get("/")
def index():
    html = INDEX_HTML.replace("__SCHEMA__", json.dumps({"features": FEATURES}))
    return Response(html, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok", model=type(MODEL).__name__)


@app.get("/api/model-info")
def model_info():
    params = MODEL.get_params()
    return jsonify(
        model=type(MODEL).__name__,
        n_neighbors=params.get("n_neighbors"),
        metric=getattr(MODEL, "effective_metric_", params.get("metric")),
        weights=params.get("weights"),
        training_samples=int(getattr(MODEL, "n_samples_fit_", 0)),
        features=FEATURE_KEYS,
        classes=[int(c) for c in CLASSES],
    )


@app.post("/api/predict")
def predict():
    x = parse_inputs(request.get_json(silent=True))
    proba = MODEL.predict_proba(x)[0]
    p_pos = float(proba[POS_IDX])
    label = int(MODEL.predict(x)[0])
    neighbors = nearest_neighbors(x)
    return jsonify(
        prediction=label,
        verdict="Heart disease likely" if label == 1 else "Heart disease unlikely",
        probability=round(p_pos, 4),
        probability_pct=round(p_pos * 100, 1),
        risk_band=risk_band(p_pos),
        probabilities={"no_disease": round(float(proba[1 - POS_IDX]), 4),
                       "disease": round(p_pos, 4)},
        neighbors=neighbors,
        n_neighbors=int(MODEL.n_neighbors),
    )


@app.post("/api/sweep")
def sweep():
    """What-if curve: vary one numeric feature, hold the rest fixed."""
    body = request.get_json(silent=True) or {}
    x = parse_inputs(body.get("inputs"))
    key = body.get("feature")
    feat = FEATURE_BY_KEY.get(key)
    if feat is None or feat["type"] != "number":
        return jsonify(error="feature must be one of the numeric inputs."), 400
    col = FEATURE_KEYS.index(key)
    values = np.linspace(feat["min"], feat["max"], 60)
    grid = np.repeat(x, len(values), axis=0)
    grid[:, col] = values
    probs = MODEL.predict_proba(grid)[:, POS_IDX]
    return jsonify(
        feature=key,
        label=feat["label"],
        unit=feat.get("unit", ""),
        current=float(x[0, col]),
        points=[{"x": round(float(v), 2), "y": round(float(p), 4)} for v, p in zip(values, probs)],
    )


# --------------------------------------------------------------------------- #
# Frontend (single page, no build step)
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>CardioScope | Heart Disease Risk Predictor</title>
<meta name="description" content="Interactive heart disease risk prediction powered by a K-Nearest Neighbors machine learning model.">
<meta name="theme-color" content="#0b1220">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%230b1220'/%3E%3Cpath d='M16 25s-8-5-8-11a4.5 4.5 0 0 1 8-2.6A4.5 4.5 0 0 1 24 14c0 6-8 11-8 11z' fill='%2334d3b0'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#f4f6fa; --bg-grad:radial-gradient(1200px 500px at 10% -10%,#dff5ef 0,transparent 60%),radial-gradient(900px 500px at 100% 0,#e3e9ff 0,transparent 55%);
  --surface:#ffffff; --surface-2:#f0f3f8; --border:#dde3ee; --text:#0f1a2e; --muted:#5b6880;
  --accent:#0f9d84; --accent-ink:#ffffff; --accent-soft:#d9f3ed;
  --low:#14946f; --mod:#c98a0a; --high:#d6403f;
  --low-soft:#d8f1e8; --mod-soft:#fbefd0; --high-soft:#fbdede;
  --shadow:0 1px 2px rgba(15,26,46,.05),0 12px 32px -12px rgba(15,26,46,.18);
  --radius:18px; --font:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; --display:'Fraunces',Georgia,serif;
}
:root[data-theme="dark"]{
  --bg:#0b1220; --bg-grad:radial-gradient(1000px 500px at 8% -10%,#0f3a38 0,transparent 60%),radial-gradient(900px 500px at 100% 0,#1a2350 0,transparent 55%);
  --surface:#121b2e; --surface-2:#18233a; --border:#243049; --text:#e8edf7; --muted:#93a0b8;
  --accent:#34d3b0; --accent-ink:#04201a; --accent-soft:#12372f;
  --low:#3ddc9b; --mod:#f0b440; --high:#ff6b6b;
  --low-soft:#123a2c; --mod-soft:#3b2f10; --high-soft:#431c21;
  --shadow:0 1px 2px rgba(0,0,0,.3),0 16px 36px -14px rgba(0,0,0,.6);
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#0b1220; --bg-grad:radial-gradient(1000px 500px at 8% -10%,#0f3a38 0,transparent 60%),radial-gradient(900px 500px at 100% 0,#1a2350 0,transparent 55%);
    --surface:#121b2e; --surface-2:#18233a; --border:#243049; --text:#e8edf7; --muted:#93a0b8;
    --accent:#34d3b0; --accent-ink:#04201a; --accent-soft:#12372f;
    --low:#3ddc9b; --mod:#f0b440; --high:#ff6b6b;
    --low-soft:#123a2c; --mod-soft:#3b2f10; --high-soft:#431c21;
    --shadow:0 1px 2px rgba(0,0,0,.3),0 16px 36px -14px rgba(0,0,0,.6);
  }
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;font-family:var(--font);background:var(--bg);background-image:var(--bg-grad);background-repeat:no-repeat;color:var(--text);line-height:1.5;min-height:100vh;-webkit-font-smoothing:antialiased}
button,input,select{font:inherit;color:inherit}
.wrap{max-width:1180px;margin:0 auto;padding:0 16px}
/* header */
header.top{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:20px 0 8px}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:40px;height:40px;border-radius:12px;background:var(--text);display:grid;place-items:center;flex:none}
.logo svg{width:22px;height:22px;fill:var(--accent)}
.brand h1{font-family:var(--display);font-size:22px;margin:0;letter-spacing:-.01em;line-height:1.1}
.brand small{display:block;color:var(--muted);font-size:12.5px;font-weight:500}
.icon-btn{border:1px solid var(--border);background:var(--surface);border-radius:12px;width:40px;height:40px;display:grid;place-items:center;cursor:pointer;box-shadow:var(--shadow)}
.icon-btn:hover{border-color:var(--accent)}
.icon-btn svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.hero{padding:18px 0 22px}
.hero h2{font-family:var(--display);font-size:clamp(30px,5vw,52px);line-height:1.06;margin:0 0 12px;letter-spacing:-.02em;max-width:14ch}
.hero h2 em{font-style:normal;color:var(--accent)}
.hero p{margin:0;color:var(--muted);max-width:60ch;font-size:16px}
.hero-grid{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr);gap:28px;align-items:center}
.eyebrow{display:inline-block;font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--accent);background:var(--accent-soft);padding:5px 12px;border-radius:999px;margin-bottom:14px}
.hero-art svg{width:100%;height:auto;display:block;filter:drop-shadow(0 18px 30px rgba(15,26,46,.18))}
.heart-beat{transform-origin:210px 140px;animation:beat 1.4s ease-in-out infinite}
@keyframes beat{0%,100%{transform:scale(1)}15%{transform:scale(1.06)}30%{transform:scale(1)}45%{transform:scale(1.04)}}
.ecg{stroke-dasharray:620;stroke-dashoffset:620;animation:draw 3.2s ease-in-out infinite}
@keyframes draw{0%{stroke-dashoffset:620}60%,100%{stroke-dashoffset:0}}
@media (max-width:920px){.hero-grid{grid-template-columns:1fr}.hero-art{max-width:460px}}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.pill{font-size:12.5px;font-weight:600;padding:6px 12px;border-radius:999px;background:var(--surface);border:1px solid var(--border);color:var(--muted)}
.pill b{color:var(--text)}
/* layout */
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:20px;align-items:start;padding-bottom:28px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}
.card-pad{padding:22px}
.card h3{margin:0;font-size:15px;font-weight:700;letter-spacing:.01em}
.card-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:6px}
.sub{color:var(--muted);font-size:13.5px;margin:0}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0 6px}
.chip{border:1px solid var(--border);background:var(--surface-2);border-radius:999px;padding:7px 14px;font-size:13px;font-weight:600;cursor:pointer;transition:.15s}
.chip:hover{border-color:var(--accent);color:var(--accent)}
.group{margin-top:22px}
.group-title{display:flex;align-items:center;gap:10px;font-size:11.5px;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);font-weight:700;margin-bottom:12px}
.group-title::after{content:"";flex:1;height:1px;background:var(--border)}
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px 20px}
.field{min-width:0}
.field.wide{grid-column:1/-1}
.field-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:6px}
.field-head label,.field-head .lbl{font-size:13.5px;font-weight:600}
.unit{font-size:12px;color:var(--muted)}
.hint{margin:6px 0 0;font-size:12px;color:var(--muted)}
.num{display:grid;grid-template-columns:minmax(0,1fr) 88px;gap:12px;align-items:center}
input[type=number]{width:100%;padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--surface-2);font-weight:600;text-align:right;-moz-appearance:textfield}
input[type=number]::-webkit-inner-spin-button{display:none}
input[type=number]:focus,.seg button:focus-visible,.chip:focus-visible,.btn:focus-visible,select:focus-visible,.icon-btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
input.invalid{border-color:var(--high)}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:999px;background:linear-gradient(to right,var(--accent) var(--p,50%),var(--border) var(--p,50%));outline:none;margin:0}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;border-radius:50%;background:var(--surface);border:3px solid var(--accent);cursor:pointer;box-shadow:0 2px 6px rgba(0,0,0,.25)}
input[type=range]::-moz-range-thumb{width:18px;height:18px;border-radius:50%;background:var(--surface);border:3px solid var(--accent);cursor:pointer}
input[type=range]:focus-visible{outline:2px solid var(--accent);outline-offset:6px}
input:disabled{opacity:.45;cursor:not-allowed}
.seg{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:6px;background:var(--surface-2);padding:4px;border-radius:12px;border:1px solid var(--border)}
.seg button{border:0;background:transparent;padding:8px 8px;border-radius:9px;font-size:13px;font-weight:600;color:var(--muted);cursor:pointer;transition:.15s}
.seg button:hover{color:var(--text)}
.seg button[aria-checked=true]{background:var(--accent);color:var(--accent-ink);box-shadow:0 2px 8px -2px rgba(0,0,0,.3)}
.check{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:12.5px;color:var(--muted);cursor:pointer;user-select:none}
.check input{accent-color:var(--accent);width:16px;height:16px}
.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:26px;align-items:center}
.btn{border:0;border-radius:12px;padding:12px 20px;font-weight:700;font-size:14.5px;cursor:pointer;transition:.15s}
.btn.primary{background:var(--accent);color:var(--accent-ink);box-shadow:0 8px 20px -8px var(--accent)}
.btn.primary:hover{transform:translateY(-1px)}
.btn.ghost{background:var(--surface-2);border:1px solid var(--border)}
.btn.ghost:hover{border-color:var(--accent)}
.switch{display:flex;align-items:center;gap:8px;margin-left:auto;font-size:13px;color:var(--muted);cursor:pointer;user-select:none}
.switch input{accent-color:var(--accent);width:16px;height:16px}
/* result */
.side{position:sticky;top:16px;display:grid;gap:20px}
.result-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.badge{font-size:12px;font-weight:700;padding:5px 12px;border-radius:999px;text-transform:uppercase;letter-spacing:.06em;background:var(--surface-2);color:var(--muted)}
.badge.low{background:var(--low-soft);color:var(--low)}
.badge.moderate{background:var(--mod-soft);color:var(--mod)}
.badge.high{background:var(--high-soft);color:var(--high)}
.gauge{position:relative;max-width:300px;margin:8px auto 0}
.gauge svg{width:100%;display:block;overflow:visible}
.gauge .track{stroke:var(--surface-2);stroke-width:16;fill:none;stroke-linecap:round}
.gauge .fill{stroke:var(--muted);stroke-width:16;fill:none;stroke-linecap:round;transition:stroke-dasharray .7s cubic-bezier(.2,.8,.2,1),stroke .4s}
.gauge .fill.low{stroke:var(--low)} .gauge .fill.moderate{stroke:var(--mod)} .gauge .fill.high{stroke:var(--high)}
.gauge-read{position:absolute;left:0;right:0;bottom:2px;text-align:center}
.pct{font-family:var(--display);font-size:50px;font-weight:700;line-height:1;letter-spacing:-.02em}
.pct small{font-size:24px;color:var(--muted)}
.gauge-cap{font-size:12px;color:var(--muted);margin-top:2px}
.verdict{text-align:center;margin:16px 0 4px;font-size:18px;font-weight:700}
.verdict-sub{text-align:center;margin:0;color:var(--muted);font-size:13.5px}
.vote{display:flex;justify-content:center;gap:8px;margin:16px 0 4px}
.dot{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;font-size:11px;font-weight:700;background:var(--low-soft);color:var(--low);border:2px solid var(--low);animation:pop .4s both}
.dot.pos{background:var(--high-soft);color:var(--high);border-color:var(--high)}
@keyframes pop{from{transform:scale(.4);opacity:0}to{transform:scale(1);opacity:1}}
.legend{display:flex;justify-content:center;gap:14px;font-size:12px;color:var(--muted);margin-bottom:6px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:baseline}
.skeleton{opacity:.55;transition:opacity .2s}
.err{display:none;margin-top:14px;padding:10px 12px;border-radius:10px;background:var(--high-soft);color:var(--high);font-size:13px;font-weight:600}
.err.show{display:block}
.empty{padding:34px 12px;text-align:center;color:var(--muted);font-size:14px}
/* tabs */
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--border);margin:0 -22px 14px;padding:0 22px;overflow-x:auto}
.tab{border:0;background:none;padding:10px 12px;font-weight:600;font-size:13.5px;color:var(--muted);cursor:pointer;border-bottom:2px solid transparent;white-space:nowrap;margin-bottom:-1px}
.tab[aria-selected=true]{color:var(--text);border-color:var(--accent)}
.tabpanel[hidden]{display:none}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--border);white-space:nowrap}
th{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:700}
td.r,th.r{text-align:right}
.tbl-wrap{overflow-x:auto;margin:0 -4px;padding:0 4px}
.tag{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:700}
.tag.pos{background:var(--high-soft);color:var(--high)} .tag.neg{background:var(--low-soft);color:var(--low)}
select{padding:7px 10px;border-radius:10px;border:1px solid var(--border);background:var(--surface-2);font-weight:600;font-size:13px}
.chart{width:100%;height:auto;display:block;margin-top:8px}
.chart text{fill:var(--muted);font-size:10.5px;font-family:var(--font)}
.chart .grid{stroke:var(--border);stroke-width:1}
.chart .line{fill:none;stroke:var(--accent);stroke-width:2.5;stroke-linejoin:round}
.chart .area{fill:var(--accent);opacity:.12}
.chart .cur{stroke:var(--text);stroke-width:1.5;stroke-dasharray:4 4}
.chart .pt{fill:var(--surface);stroke:var(--accent);stroke-width:3}
.hist{list-style:none;margin:0;padding:0;display:grid;gap:8px}
.hist button{width:100%;display:flex;justify-content:space-between;align-items:center;gap:10px;border:1px solid var(--border);background:var(--surface-2);border-radius:12px;padding:10px 12px;cursor:pointer;text-align:left;font-size:13px}
.hist button:hover{border-color:var(--accent)}
.hist .meta{color:var(--muted);font-size:12px}
.disclaimer{margin:4px 0 40px;padding:16px 18px;border-radius:14px;background:var(--surface);border:1px dashed var(--border);font-size:13px;color:var(--muted)}
.disclaimer b{color:var(--text)}
footer{padding:0 0 36px;color:var(--muted);font-size:12.5px;text-align:center}
.toast{position:fixed;left:50%;bottom:24px;transform:translate(-50%,20px);background:var(--text);color:var(--bg);padding:10px 16px;border-radius:12px;font-size:13.5px;font-weight:600;opacity:0;pointer-events:none;transition:.25s;z-index:9}
.toast.show{opacity:1;transform:translate(-50%,0)}
@media (max-width:920px){
  main{grid-template-columns:1fr}
  .side{position:static}
}
@media (max-width:560px){
  .fields{grid-template-columns:1fr}
  .card-pad{padding:18px}
  .tabs{margin:0 -18px 14px;padding:0 18px}
  .switch{margin-left:0;width:100%}
  .btn{flex:1}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand">
      <div class="logo" aria-hidden="true"><svg viewBox="0 0 32 32"><path d="M16 27S5 20.5 5 12.6A6.1 6.1 0 0 1 16 9a6.1 6.1 0 0 1 11 3.6C27 20.5 16 27 16 27z"/></svg></div>
      <div><h1>CardioScope</h1><small>Machine-learning heart risk explorer</small></div>
    </div>
    <button class="icon-btn" id="themeBtn" type="button" aria-label="Toggle colour theme" title="Toggle theme">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
    </button>
  </header>

  <section class="hero">
    <div class="hero-grid">
      <div class="hero-copy">
        <span class="eyebrow">AI-powered health screening demo</span>
        <h2>Heart Disease <em>Risk Predictor</em></h2>
        <p>Enter a patient's clinical measurements and get an instant risk estimate from a trained machine-learning model, along with the similar patients behind every result.</p>
        <div class="pills" id="modelPills"></div>
      </div>
      <div class="hero-art" aria-hidden="true">
        <svg viewBox="0 0 420 300" role="img">
          <defs>
            <linearGradient id="gBg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="var(--accent)" stop-opacity=".28"/><stop offset="1" stop-color="#5b7cfa" stop-opacity=".22"/></linearGradient>
            <linearGradient id="gHeart" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff7a85"/><stop offset="1" stop-color="#e03a55"/></linearGradient>
          </defs>
          <rect x="4" y="4" width="412" height="292" rx="28" fill="url(#gBg)" stroke="var(--border)"/>
          <g stroke="var(--border)" stroke-width="1" opacity=".7">
            <path d="M40 60H380M40 110H380M40 160H380M40 210H380M40 260H380"/>
            <path d="M70 30V270M140 30V270M210 30V270M280 30V270M350 30V270"/>
          </g>
          <circle cx="210" cy="132" r="92" fill="var(--accent)" opacity=".12"/>
          <circle cx="210" cy="132" r="64" fill="var(--accent)" opacity=".12"/>
          <g transform="translate(210 158) scale(.82) translate(-210 -140)"><path class="heart-beat" d="M210 222S112 164 112 106c0-30 22-50 49-50 20 0 38 11 49 29 11-18 29-29 49-29 27 0 49 20 49 50 0 58-98 116-98 116z" fill="url(#gHeart)"/>
          <path d="M146 76c10-12 26-16 40-10" stroke="#fff" stroke-opacity=".55" stroke-width="6" stroke-linecap="round" fill="none"/></g>
          <path class="ecg" d="M24 218H110L132 218L150 176L172 252L198 150L222 238L242 204H268L282 218H396" fill="none" stroke="var(--text)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
          <g font-family="Inter,system-ui,sans-serif" font-weight="700">
            <rect x="268" y="40" width="118" height="46" rx="14" fill="var(--surface)" stroke="var(--border)"/>
            <circle cx="288" cy="63" r="8" fill="var(--accent)"/>
            <text x="304" y="60" font-size="10" fill="var(--muted)">HEART RATE</text>
            <text x="304" y="77" font-size="15" fill="var(--text)">72 bpm</text>
            <rect x="34" y="40" width="104" height="46" rx="14" fill="var(--surface)" stroke="var(--border)"/>
            <circle cx="54" cy="63" r="8" fill="#5b7cfa"/>
            <text x="70" y="60" font-size="10" fill="var(--muted)">BLOOD PRESSURE</text>
            <text x="70" y="77" font-size="15" fill="var(--text)">120/80</text>
          </g>
        </svg>
      </div>
    </div>
  </section>

  <main>
    <section class="card card-pad" aria-labelledby="formTitle">
      <div class="card-head"><h3 id="formTitle">Patient data</h3></div>
      <p class="sub">Start from an example profile or enter your own values.</p>
      <div class="presets" id="presets"></div>
      <form id="form" novalidate autocomplete="off"></form>
      <div class="actions">
        <button class="btn primary" id="analyzeBtn" type="button">Analyze risk</button>
        <button class="btn ghost" id="resetBtn" type="button">Reset</button>
        <label class="switch"><input type="checkbox" id="liveToggle" checked> Live prediction</label>
      </div>
      <div class="err" id="err" role="alert"></div>
    </section>

    <aside class="side" aria-live="polite">
      <section class="card card-pad" id="resultCard">
        <div class="result-top"><h3>Prediction</h3><span class="badge" id="badge">Waiting</span></div>
        <div class="gauge">
          <svg viewBox="0 0 200 112" aria-hidden="true">
            <path class="track" d="M 16 100 A 84 84 0 0 1 184 100" pathLength="100"/>
            <path class="fill" id="gaugeFill" d="M 16 100 A 84 84 0 0 1 184 100" pathLength="100" stroke-dasharray="0 100"/>
          </svg>
          <div class="gauge-read"><div class="pct"><span id="pct">--</span><small>%</small></div><div class="gauge-cap">probability of heart disease</div></div>
        </div>
        <div class="verdict" id="verdict">Enter patient data</div>
        <p class="verdict-sub" id="verdictSub">Results appear here instantly.</p>
        <div class="vote" id="vote"></div>
        <div class="legend" id="voteLegend" hidden><span><i style="background:var(--high)"></i>Disease</span><span><i style="background:var(--low)"></i>No disease</span></div>
      </section>

      <section class="card card-pad">
        <div class="tabs" role="tablist">
          <button class="tab" role="tab" id="t-nb" aria-selected="true" aria-controls="p-nb">Similar patients</button>
          <button class="tab" role="tab" id="t-sw" aria-selected="false" aria-controls="p-sw">What-if curve</button>
          <button class="tab" role="tab" id="t-hi" aria-selected="false" aria-controls="p-hi">History</button>
        </div>
        <div class="tabpanel" id="p-nb" role="tabpanel" aria-labelledby="t-nb">
          <p class="sub" style="margin-bottom:8px">The model votes using the closest matches from its training data.</p>
          <div class="tbl-wrap"><table>
            <thead><tr><th>Age</th><th>Sex</th><th>Pain</th><th class="r">Chol</th><th class="r">HR</th><th class="r">Dist</th><th>Outcome</th></tr></thead>
            <tbody id="nbBody"><tr><td colspan="7" class="empty">No prediction yet.</td></tr></tbody>
          </table></div>
        </div>
        <div class="tabpanel" id="p-sw" role="tabpanel" aria-labelledby="t-sw" hidden>
          <div class="card-head"><p class="sub">How risk changes as one measurement varies.</p>
            <select id="sweepSel" aria-label="Feature to vary"></select></div>
          <div id="chartBox"></div>
        </div>
        <div class="tabpanel" id="p-hi" role="tabpanel" aria-labelledby="t-hi" hidden>
          <ul class="hist" id="hist"><li class="empty">Press "Analyze risk" to save a result here.</li></ul>
        </div>
      </section>
    </aside>
  </main>

  <div class="disclaimer"><b>Not medical advice.</b> This tool is a machine-learning demonstration trained on a small public dataset. It is not a diagnostic device and must not be used to make clinical decisions. Always consult a qualified healthcare professional.</div>
  <footer>CardioScope &middot; K-Nearest Neighbors &middot; Flask</footer>
</div>
<div class="toast" id="toast" role="status"></div>

<script>
const SCHEMA = __SCHEMA__;
const $ = (s, r = document) => r.querySelector(s);
const FEATS = SCHEMA.features;
const BY = Object.fromEntries(FEATS.map(f => [f.key, f]));
const defaults = Object.fromEntries(FEATS.map(f => [f.key, f.default]));
const state = { ...defaults };
const lastValue = {};                 // remembers a value while "not measured" is ticked

/* ---------- presets (example profiles) ---------- */
const PRESETS = [
  { name: "Low-risk profile", v: { Age: 35, Sex: 0, ChestPainType: 1, RestingBP: 118, Cholesterol: 190, FastingBS: 0, RestingECG: 1, MaxHR: 176, ExerciseAngina: 0, Oldpeak: 0, ST_Slope: 2 } },
  { name: "Borderline profile", v: { Age: 50, Sex: 1, ChestPainType: 2, RestingBP: 130, Cholesterol: 230, FastingBS: 0, RestingECG: 1, MaxHR: 160, ExerciseAngina: 0, Oldpeak: 1, ST_Slope: 1 } },
  { name: "High-risk profile", v: { Age: 62, Sex: 1, ChestPainType: 0, RestingBP: 150, Cholesterol: 260, FastingBS: 1, RestingECG: 2, MaxHR: 108, ExerciseAngina: 1, Oldpeak: 2.4, ST_Slope: 1 } },
];

/* ---------- build the form from the server schema ---------- */
function buildForm() {
  const form = $("#form");
  const groups = [...new Set(FEATS.map(f => f.group))];
  form.innerHTML = "";
  for (const g of groups) {
    const sec = document.createElement("div");
    sec.className = "group";
    sec.innerHTML = `<div class="group-title">${g}</div><div class="fields"></div>`;
    const box = $(".fields", sec);
    for (const f of FEATS.filter(x => x.group === g)) box.appendChild(f.type === "number" ? numField(f) : choiceField(f));
    form.appendChild(sec);
  }
}
function numField(f) {
  const el = document.createElement("div");
  el.className = "field";
  el.dataset.key = f.key;
  el.innerHTML = `
    <div class="field-head"><label for="n-${f.key}">${f.label}</label><span class="unit">${f.unit || ""}</span></div>
    <div class="num">
      <input type="range" id="r-${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}" aria-label="${f.label} slider">
      <input type="number" id="n-${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}" inputmode="decimal">
    </div>
    ${f.hint ? `<p class="hint">${f.hint}</p>` : ""}
    ${f.missing_value !== undefined ? `<label class="check"><input type="checkbox" id="m-${f.key}"> Not measured (sent as ${f.missing_value})</label>` : ""}`;
  const r = $(`#r-${f.key}`, el), n = $(`#n-${f.key}`, el);
  const sync = (v, from) => {
    if (!Number.isFinite(v)) return;
    state[f.key] = v;
    if (from !== "r") r.value = v;
    if (from !== "n") n.value = v;
    paintRange(r);
    n.classList.toggle("invalid", v < f.min || v > f.max);
    schedule();
  };
  r.addEventListener("input", () => sync(parseFloat(r.value), "r"));
  n.addEventListener("input", () => { const v = parseFloat(n.value); if (Number.isFinite(v)) sync(v, "n"); });
  n.addEventListener("blur", () => { if (!Number.isFinite(parseFloat(n.value))) n.value = state[f.key]; });
  const m = $(`#m-${f.key}`, el);
  if (m) m.addEventListener("change", () => {
    if (m.checked) { lastValue[f.key] = state[f.key] || f.default; state[f.key] = f.missing_value; n.value = f.missing_value; r.disabled = n.disabled = true; r.value = f.min; }
    else { const v = lastValue[f.key] ?? f.default; state[f.key] = v; r.disabled = n.disabled = false; r.value = n.value = v; }
    paintRange(r); schedule();
  });
  paintRange(r);
  return el;
}
function choiceField(f) {
  const el = document.createElement("div");
  el.className = "field" + (f.options.length > 2 ? " wide" : "");
  el.dataset.key = f.key;
  el.innerHTML = `
    <div class="field-head"><span class="lbl" id="l-${f.key}">${f.label}</span></div>
    <div class="seg" role="radiogroup" aria-labelledby="l-${f.key}">
      ${f.options.map(o => `<button type="button" role="radio" data-v="${o.value}" aria-checked="${o.value === f.default}">${o.label}</button>`).join("")}
    </div>
    ${f.hint ? `<p class="hint">${f.hint}</p>` : ""}`;
  $(".seg", el).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    state[f.key] = Number(b.dataset.v); paintSeg(el, f.key); schedule();
  });
  return el;
}
function paintRange(r) { r.style.setProperty("--p", ((r.value - r.min) / (r.max - r.min) * 100) + "%"); }
function paintSeg(el, key) { el.querySelectorAll("button").forEach(b => b.setAttribute("aria-checked", Number(b.dataset.v) === state[key])); }
function pushStateToUI() {
  for (const f of FEATS) {
    const el = $(`.field[data-key="${f.key}"]`);
    if (f.type === "choice") { paintSeg(el, f.key); continue; }
    const r = $(`#r-${f.key}`, el), n = $(`#n-${f.key}`, el), m = $(`#m-${f.key}`, el);
    const missing = f.missing_value !== undefined && state[f.key] === f.missing_value;
    if (m) m.checked = missing;
    r.disabled = n.disabled = missing;
    r.value = missing ? f.min : state[f.key]; n.value = state[f.key]; paintRange(r);
    n.classList.remove("invalid");
  }
}

/* ---------- API ---------- */
let reqId = 0, timer = null;
function schedule() { if ($("#liveToggle").checked) { clearTimeout(timer); timer = setTimeout(() => run(false), 220); } }
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let d = {}; try { d = await r.json(); } catch (_) {}
  if (!r.ok) throw new Error(d.error || `Request failed (${r.status})`);
  return d;
}
async function run(save) {
  const id = ++reqId, err = $("#err");
  err.classList.remove("show");
  $("#resultCard").classList.add("skeleton");
  try {
    const [pred, sw] = await Promise.all([
      post("/api/predict", state),
      post("/api/sweep", { inputs: state, feature: $("#sweepSel").value }),
    ]);
    if (id !== reqId) return;
    renderResult(pred); renderSweep(sw);
    if (save) { addHistory(pred); toast("Saved to history"); if (window.innerWidth <= 920) $("#resultCard").scrollIntoView({ behavior: "smooth", block: "start" }); }
  } catch (e) {
    if (id !== reqId) return;
    err.textContent = e.message || "Something went wrong."; err.classList.add("show");
  } finally { if (id === reqId) $("#resultCard").classList.remove("skeleton"); }
}

/* ---------- rendering ---------- */
const BAND_TEXT = { low: "Low risk", moderate: "Moderate risk", high: "High risk" };
let shown = 0;
function animateNumber(to) {
  const from = shown, t0 = performance.now(), dur = 600;
  const el = $("#pct");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) { el.textContent = Math.round(to); shown = to; return; }
  (function step(t) {
    const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = Math.round(from + (to - from) * e);
    if (k < 1) requestAnimationFrame(step); else shown = to;
  })(t0);
}
function renderResult(d) {
  const band = d.risk_band;
  const fill = $("#gaugeFill");
  fill.setAttribute("class", "fill " + band);
  fill.setAttribute("stroke-dasharray", `${d.probability_pct} 100`);
  animateNumber(d.probability_pct);
  const b = $("#badge"); b.className = "badge " + band; b.textContent = BAND_TEXT[band];
  $("#verdict").textContent = d.verdict;
  const pos = d.neighbors.filter(n => n.outcome === 1).length;
  $("#verdictSub").textContent = d.neighbors.length
    ? `${pos} of ${d.neighbors.length} most similar patients had heart disease.`
    : `Predicted probability from ${d.n_neighbors} nearest neighbors.`;
  const vote = $("#vote"); vote.innerHTML = "";
  d.neighbors.forEach((n, i) => {
    const s = document.createElement("span");
    s.className = "dot" + (n.outcome === 1 ? " pos" : ""); s.style.animationDelay = (i * 60) + "ms";
    s.textContent = n.outcome === 1 ? "+" : "-"; s.title = n.outcome === 1 ? "Heart disease" : "No heart disease";
    vote.appendChild(s);
  });
  $("#voteLegend").hidden = !d.neighbors.length;
  const body = $("#nbBody");
  body.innerHTML = d.neighbors.length ? d.neighbors.map(n => `<tr>
      <td>${n.Age}</td><td>${n.Sex}</td><td>${n.ChestPainType}</td><td class="r">${n.Cholesterol || "n/a"}</td><td class="r">${n.MaxHR}</td><td class="r">${n.distance}</td>
      <td><span class="tag ${n.outcome === 1 ? "pos" : "neg"}">${n.outcome === 1 ? "Disease" : "Normal"}</span></td></tr>`).join("")
    : `<tr><td colspan="7" class="empty">Neighbor details unavailable.</td></tr>`;
  window._last = d;
}
function renderSweep(d) {
  const W = 420, H = 220, L = 38, R = 14, T = 12, B = 34;
  const xs = d.points.map(p => p.x), x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - v) * (H - T - B);
  const path = d.points.map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join(" ");
  const area = `${path} L${X(x1)} ${Y(0)} L${X(x0)} ${Y(0)} Z`;
  const cur = Math.min(Math.max(d.current, x0), x1);
  const near = d.points.reduce((a, p) => Math.abs(p.x - cur) < Math.abs(a.x - cur) ? p : a);
  const grid = [0, .25, .5, .75, 1].map(v => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 3}" text-anchor="end">${Math.round(v * 100)}%</text>`).join("");
  const ticks = [0, .5, 1].map(k => { const v = x0 + (x1 - x0) * k; return `<text x="${X(v)}" y="${H - 14}" text-anchor="${k === 0 ? "start" : k === 1 ? "end" : "middle"}">${Math.round(v * 10) / 10}</text>`; }).join("");
  $("#chartBox").innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted risk versus ${d.label}">
    ${grid}<path class="area" d="${area}"/><path class="line" d="${path}"/>
    <line class="cur" x1="${X(cur)}" x2="${X(cur)}" y1="${T}" y2="${H - B}"/>
    <circle class="pt" cx="${X(cur)}" cy="${Y(near.y)}" r="6"/>${ticks}
    <text x="${W / 2}" y="${H - 1}" text-anchor="middle">${d.label}${d.unit ? " (" + d.unit + ")" : ""}</text></svg>`;
}

/* ---------- history ---------- */
const history = [];
function addHistory(d) {
  history.unshift({ state: { ...state }, pct: d.probability_pct, band: d.risk_band, t: new Date() });
  history.splice(6);
  const ul = $("#hist");
  ul.innerHTML = history.map((h, i) => `<li><button type="button" data-i="${i}">
      <span><b>${h.pct}%</b> &middot; ${BAND_TEXT[h.band]}<br><span class="meta">Age ${h.state.Age}, ${h.state.Sex ? "male" : "female"}, BP ${h.state.RestingBP}, HR ${h.state.MaxHR}</span></span>
      <span class="meta">${h.t.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span></button></li>`).join("");
}
$("#hist").addEventListener("click", e => {
  const b = e.target.closest("button[data-i]"); if (!b) return;
  Object.assign(state, history[+b.dataset.i].state); pushStateToUI(); run(false); toast("Inputs restored");
});

/* ---------- misc UI ---------- */
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(t._t); t._t = setTimeout(() => t.classList.remove("show"), 1800); }
function setTab(id) {
  document.querySelectorAll(".tab").forEach(t => t.setAttribute("aria-selected", t.id === "t-" + id));
  document.querySelectorAll(".tabpanel").forEach(p => p.hidden = p.id !== "p-" + id);
}
document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => setTab(t.id.slice(2))));

PRESETS.forEach(p => {
  const b = document.createElement("button");
  b.type = "button"; b.className = "chip"; b.textContent = p.name;
  b.addEventListener("click", () => { Object.assign(state, p.v); pushStateToUI(); run(false); toast(p.name + " loaded"); });
  $("#presets").appendChild(b);
});
FEATS.filter(f => f.type === "number").forEach(f => $("#sweepSel").add(new Option(f.label, f.key)));
$("#sweepSel").addEventListener("change", () => run(false));
$("#analyzeBtn").addEventListener("click", () => run(true));
$("#resetBtn").addEventListener("click", () => { Object.assign(state, defaults); pushStateToUI(); run(false); });
$("#liveToggle").addEventListener("change", e => { if (e.target.checked) run(false); });

/* theme */
function applyTheme(t) { if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme; }
try { applyTheme(localStorage.getItem("theme")); } catch (_) {}
$("#themeBtn").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const next = cur === "dark" ? "light" : "dark"; applyTheme(next);
  try { localStorage.setItem("theme", next); } catch (_) {}
});

/* model info pills */
fetch("/api/model-info").then(r => r.json()).then(m => {
  $("#modelPills").innerHTML = [
    ["Model", "K-Nearest Neighbors"], ["k", m.n_neighbors], ["Metric", m.metric], ["Training patients", m.training_samples], ["Features", m.features.length],
  ].map(([a, b]) => `<span class="pill">${a}: <b>${b}</b></span>`).join("");
}).catch(() => {});

buildForm();
run(false);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
