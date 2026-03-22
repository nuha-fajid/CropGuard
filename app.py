import os

# ── Must be set before TF/Keras is imported ──────────────────
# Forces TF 2.16 to use tf-keras (Keras 2) instead of Keras 3.
# Install with: pip install tf-keras==2.16.0
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import uuid
import json
import cv2
import numpy as np
from PIL import Image

import tensorflow as tf
import tf_keras as keras
from tf_keras.applications.efficientnet import preprocess_input

from flask import (Flask, render_template, request, session,
                   redirect, url_for, send_from_directory)

# ============================================================
# APP SETUP
# ============================================================
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB


# ============================================================
# CONFIDENCE THRESHOLDS
# ─────────────────────────────────────────────────────────────
#  >= 70  (TIER 1) → show treatment directly
#  50–69  (TIER 2) → questionnaire → diagnostic rules → result
#  < 50   (TIER 3) → treatment + low-confidence warning + nutrient guide
# ============================================================
TIER_HIGH   = 70.0
TIER_MEDIUM = 50.0


# ============================================================
# LOAD DATA FILES
# ============================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

treatment_data    = load_json("data/treatment_database.json")
plant_conditions  = load_json("data/plant_conditions.json")
nutrient_data     = load_json("data/nutrient_deficiencies.json")
general_questions = load_json("data/questions.json")

PLANTS_WITH_CONDITIONS = set(plant_conditions.keys())
# Case-insensitive lookup map: lowercase plant name → original key in plant_conditions
_PLANT_KEY_MAP = {k.lower(): k for k in plant_conditions.keys()}

def _resolve_plant_key(plant: str) -> str:
    """Return the exact plant_conditions key matching plant (case-insensitive), or original."""
    return _PLANT_KEY_MAP.get(plant.lower(), plant)


# ============================================================
# PLANT PREFIX MAP
# Maps URL slug → substring used to filter CLASS_NAMES.
# Must match the class name format produced by the training
# script's MultiDatasetGenerator (all lowercase, underscores).
# ============================================================
PLANT_PREFIX_MAP = {
    "corn":   "corn_(maize)",
    "pepper": "pepper,_bell",
}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

# Must match target_size used in MultiDatasetGenerator (300, 300)
MODEL_INPUT_SIZE = (300, 300)


# ============================================================
# KERAS VERSION COMPATIBILITY PATCHES
# ─────────────────────────────────────────────────────────────
# Models saved with Keras 3 / TF 2.16+ embed config keys that
# older Keras versions cannot deserialize. Three issues patched:
#
#  1. 'batch_shape' in InputLayer config
#     → older Keras expects 'batch_input_shape'
#
#  2. dtype stored as {'class_name': 'DTypePolicy', ...} dict
#     → older Keras doesn't know DTypePolicy; extract the name
#       string and register a dummy class as fallback
#
#  3. 'CompatibleInputLayer' class name written by some TF builds
#     → alias it to the standard InputLayer
#
# All three patches are applied at module load and are safe to
# leave in permanently — they only activate when the relevant
# keys are actually present in the config.
# ============================================================

# ── Patch 1 & 2: InputLayer.from_config ──────────────────────
_original_input_layer_from_config = keras.layers.InputLayer.from_config

@classmethod
def _patched_input_layer_from_config(cls, config):
    config = dict(config)                                  # never mutate the original
    # Patch 1 — batch_shape → input_shape + batch_size split out
    # (batch_input_shape as a plain list triggers 'as_list' errors on some TF builds;
    #  splitting into shape= and batch_size= is the most compatible approach)
    if 'batch_shape' in config:
        batch_shape = config.pop('batch_shape')
        config['batch_size']  = batch_shape[0]            # None for dynamic batch
        config['input_shape'] = tuple(batch_shape[1:])    # (300, 300, 3)
    # Patch 2 — dtype dict → plain string
    if isinstance(config.get('dtype'), dict):
        config['dtype'] = config['dtype'].get('config', {}).get('name', 'float32')
    return _original_input_layer_from_config.__func__(cls, config)

keras.layers.InputLayer.from_config = _patched_input_layer_from_config

# ── Patch 2b: DTypePolicy dummy — handles Rescaling and other
#    layers that store dtype as a DTypePolicy dict ─────────────
class _DummyDTypePolicy:
    """Stub so Keras doesn't crash when it encounters DTypePolicy
    in a saved config. We only need it to survive deserialization;
    the actual dtype is resolved from the 'name' field."""
    def __init__(self, name='float32', **kwargs):
        self.name = name
    def get_config(self):
        return {'name': self.name}

# Register under the name Keras will look up
try:
    keras.utils.get_custom_objects()['DTypePolicy'] = _DummyDTypePolicy
except Exception:
    pass  # already registered or not needed on this version

# ── Patch 3: CompatibleInputLayer alias ──────────────────────
try:
    keras.utils.get_custom_objects()['CompatibleInputLayer'] = keras.layers.InputLayer
except Exception:
    pass

# ── Patch 2c: Generic from_config dtype fix for ALL layers ───
# Some layers (e.g. Rescaling) hit the DTypePolicy issue in
# their own from_config. Wrap the base Layer.from_config once.
_original_layer_from_config = keras.layers.Layer.from_config

@classmethod
def _patched_layer_from_config(cls, config, custom_objects=None):
    config = dict(config)
    if isinstance(config.get('dtype'), dict):
        config['dtype'] = config['dtype'].get('config', {}).get('name', 'float32')
    # Older TF's Layer.from_config only accepts (cls, config) — no custom_objects.
    # Inspect the original signature and call accordingly.
    import inspect
    sig = inspect.signature(_original_layer_from_config.__func__)
    if 'custom_objects' in sig.parameters and custom_objects:
        return _original_layer_from_config.__func__(cls, config, custom_objects)
    return _original_layer_from_config.__func__(cls, config)

keras.layers.Layer.from_config = _patched_layer_from_config


# ============================================================
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
# Tries .h5 first (most compatible — no DTypePolicy issues),
# then falls back to .keras.
# Training script saves both formats via SafeModelCheckpoint.
#
# IMPORTANT: Never use mixed_float16 in training if you want
# the .keras file to load here — it embeds DTypePolicy which
# Keras 2.x cannot deserialize. The training script has been
# fixed to use float32 only.
# ============================================================
def load_model_safe():
    # ── TF SavedModel folders (most version-compatible format) ──
    savedmodel_candidates = [
        "model/efficientnet_b3_savedmodel",   # ← correct model, use first
        "model/exported_model",
        "model/best_model_savedmodel",
        "model/best_model_final_savedmodel",
    ]
    for path in savedmodel_candidates:
        if os.path.isdir(path):
            try:
                # Use tf.saved_model.load directly — returns a callable
                # _UserObject but we wrap inference ourselves in predict_fn
                _saved = tf.saved_model.load(path)
                _infer = _saved.signatures['serving_default']

                # Build a thin wrapper that mimics model.predict()
                class _SavedModelWrapper:
                    def __init__(self, infer_fn, input_key, output_key):
                        self.infer_fn   = infer_fn
                        self.input_key  = input_key
                        self.output_key = output_key
                        # Expose output_shape so the sanity check works
                        out = list(infer_fn.structured_outputs.values())[0]
                        self.output_shape = tuple(out.shape.as_list())

                    def predict(self, x, verbose=0):
                        import tensorflow as tf
                        tensor = tf.cast(x, tf.float32)
                        result = self.infer_fn(**{self.input_key: tensor})
                        return result[self.output_key].numpy()

                    def __call__(self, x, training=False):
                        import tensorflow as tf
                        tensor = tf.cast(x, tf.float32)
                        result = self.infer_fn(**{self.input_key: tensor})
                        return result[self.output_key]

                # Detect input/output key names from the signature
                input_key  = list(_infer.structured_input_signature[1].keys())[0]
                output_key = list(_infer.structured_outputs.keys())[0]
                model = _SavedModelWrapper(_infer, input_key, output_key)
                print(f"✅ Model loaded (SavedModel) from: {path}")
                print(f"   input_key={input_key}  output_key={output_key}  output_shape={model.output_shape}")
                return model
            except Exception as e:
                import traceback
                print(f"⚠️  Failed to load SavedModel {path}: {e}")
                traceback.print_exc()

    # ── Legacy .h5 / .keras files ────────────────────────────────
    candidates = [
        "model/best_model.h5",
        "model/best_model_final.h5",
        "model/best_model_phase1_backup.h5",
        "model/best_model.keras",
        "model/best_model_final.keras",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                model = tf.keras.models.load_model(path, compile=False)
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                    loss=tf.keras.losses.CategoricalCrossentropy(),
                    metrics=['accuracy']
                )
                print(f"✅ Model loaded from: {path}")
                return model
            except Exception as e:
                import traceback
                print(f"⚠️  Failed to load {path}: {e}")
                traceback.print_exc()
    raise FileNotFoundError(
        "No model file found. Tried SavedModel dirs: " +
        ", ".join(savedmodel_candidates) +
        "  and files: " + ", ".join(candidates) +
        "\nRe-save your model in the training environment using:\n"
        "  model.save('model/best_model_savedmodel', save_format='tf')"
    )

keras_model = load_model_safe()


# ============================================================
# CLASS NAMES
# ─────────────────────────────────────────────────────────────
# CRITICAL: This list must be in EXACTLY the same order as
# train_generator.class_names from the training script.
# The training script builds this list by:
#   1. Adding mango classes first (sorted alphabetically)
#   2. Then plant, rice, wheat folder-based classes
# All names are lowercased with spaces→underscores by the
# generator. Do NOT reorder or rename entries here.
#
# After retraining, regenerate this list from class_indices.json:
#   with open('class_indices.json') as f:
#       d = json.load(f)
#   CLASS_NAMES = [k for k, v in sorted(d.items(), key=lambda x: x[1])]
# ============================================================
CLASS_NAMES = [
    # ── Mango (8 classes, added first by pre-split mango loader) ──
    "mango_anthracnose",                                         # 0
    "mango_bacterial canker",                                    # 1
    "mango_cutting weevil",                                      # 2
    "mango_die back",                                            # 3
    "mango_gall midge",                                          # 4
    "mango_healthy",                                             # 5
    "mango_powdery mildew",                                      # 6
    "mango_sooty mould",                                         # 7
    # ── Plant dataset (38 classes, folder-based, sorted) ──────────
    "plant_apple___apple_scab",                                  # 8
    "plant_apple___black_rot",                                   # 9
    "plant_apple___cedar_apple_rust",                            # 10
    "plant_apple___healthy",                                     # 11
    "plant_blueberry___healthy",                                 # 12
    "plant_cherry_(including_sour)___powdery_mildew",            # 13
    "plant_cherry_(including_sour)___healthy",                   # 14
    "plant_corn_(maize)___cercospora_leaf_spot_gray_leaf_spot",  # 15
    "plant_corn_(maize)___common_rust_",                         # 16
    "plant_corn_(maize)___northern_leaf_blight",                 # 17
    "plant_corn_(maize)___healthy",                              # 18
    "plant_grape___black_rot",                                   # 19
    "plant_grape___esca_(black_measles)",                        # 20
    "plant_grape___leaf_blight_(isariopsis_leaf_spot)",          # 21
    "plant_grape___healthy",                                     # 22
    "plant_orange___haunglongbing_(citrus_greening)",            # 23
    "plant_peach___bacterial_spot",                              # 24
    "plant_peach___healthy",                                     # 25
    "plant_pepper,_bell___bacterial_spot",                       # 26
    "plant_pepper,_bell___healthy",                              # 27
    "plant_potato___early_blight",                               # 28
    "plant_potato___late_blight",                                # 29
    "plant_potato___healthy",                                    # 30
    "plant_raspberry___healthy",                                 # 31
    "plant_soybean___healthy",                                   # 32
    "plant_squash___powdery_mildew",                             # 33
    "plant_strawberry___leaf_scorch",                            # 34
    "plant_strawberry___healthy",                                # 35
    "plant_tomato___bacterial_spot",                             # 36
    "plant_tomato___early_blight",                               # 37
    "plant_tomato___late_blight",                                # 38
    "plant_tomato___leaf_mold",                                  # 39
    "plant_tomato___septoria_leaf_spot",                         # 40
    "plant_tomato___spider_mites_two-spotted_spider_mite",       # 41
    "plant_tomato___target_spot",                                # 42
    "plant_tomato___tomato_yellow_leaf_curl_virus",              # 43
    "plant_tomato___tomato_mosaic_virus",                        # 44
    "plant_tomato___healthy",                                    # 45
    # ── Rice dataset (4 classes) ───────────────────────────────────
    "rice_brownspot",                                            # 46
    "rice_healthy",                                              # 47
    "rice_hispa",                                                # 48
    "rice_leafblast",                                            # 49
    # ── Wheat dataset (15 classes) ────────────────────────────────
    "wheat_aphid",                                               # 50
    "wheat_black_rust",                                          # 51
    "wheat_blast",                                               # 52
    "wheat_brown_rust",                                          # 53
    "wheat_common_root_rot",                                     # 54
    "wheat_fusarium_head_blight",                                # 55
    "wheat_healthy",                                             # 56
    "wheat_leaf_blight",                                         # 57
    "wheat_mildew",                                              # 58
    "wheat_mite",                                                # 59
    "wheat_septoria",                                            # 60
    "wheat_smut",                                                # 61
    "wheat_stem_fly",                                            # 62
    "wheat_tan_spot",                                            # 63
    "wheat_yellow_rust",                                         # 64
]

# ── Runtime sanity check — catches order/count mismatches immediately ──
try:
    _model_output_size = keras_model.output_shape[-1]
except AttributeError:
    # SavedModel loaded via tf.saved_model.load — infer output size from a dummy pass
    import numpy as np
    _dummy = np.zeros((1, 300, 300, 3), dtype=np.float32)
    _model_output_size = keras_model.predict(_dummy, verbose=0).shape[-1]
assert len(CLASS_NAMES) == _model_output_size, (
    f"❌ CLASS_NAMES has {len(CLASS_NAMES)} entries but model outputs "
    f"{_model_output_size} classes. "
    f"Regenerate CLASS_NAMES from class_indices.json after retraining."
)
print(f"✅ CLASS_NAMES verified: {len(CLASS_NAMES)} classes match model output.")


# ============================================================
# HELPER — VALIDATE CLASS_NAMES AGAINST class_indices.json
# Called once at startup. Logs mismatches but never crashes the app.
# ============================================================
def validate_class_names():
    path = "data/class_indices.json"
    if not os.path.exists(path):
        path = "class_indices.json"
    if not os.path.exists(path):
        print("⚠️  class_indices.json not found — skipping class name validation.")
        return

    try:
        with open(path, "r") as f:
            index_map = json.load(f)   # {"class_name": index, ...}

        from_json = [k for k, v in sorted(index_map.items(), key=lambda x: x[1])]

        mismatches = []
        for i, (a, b) in enumerate(zip(CLASS_NAMES, from_json)):
            if a != b:
                mismatches.append(f"  index {i}: app='{a}'  json='{b}'")

        if len(CLASS_NAMES) != len(from_json):
            print(f"⚠️  CLASS_NAMES length {len(CLASS_NAMES)} ≠ "
                  f"class_indices.json length {len(from_json)}")

        if mismatches:
            print("⚠️  CLASS_NAMES mismatches with class_indices.json:")
            for m in mismatches[:10]:
                print(m)
            if len(mismatches) > 10:
                print(f"  ... and {len(mismatches)-10} more.")
        else:
            print("✅ CLASS_NAMES perfectly match class_indices.json")
    except Exception as e:
        print(f"⚠️  Class name validation failed (non-fatal): {e}")

validate_class_names()


# ============================================================
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────
# Must exactly match MultiDatasetGenerator.__getitem__:
#   1. Resize to (300, 300)  ← EfficientNetB3 native size
#   2. Convert to float32
#   3. Apply EfficientNet preprocess_input
#   4. Add batch dimension → shape (1, 300, 300, 3)
#
# DO NOT divide by 255 or apply any other normalisation —
# preprocess_input handles everything.
# ============================================================
def preprocess_image(image: Image.Image) -> np.ndarray:
    image     = image.resize(MODEL_INPUT_SIZE, Image.BILINEAR)
    img_array = np.array(image, dtype=np.float32)
    img_array = preprocess_input(img_array)        # EfficientNet normalisation
    return np.expand_dims(img_array, axis=0)       # (1, 300, 300, 3)


# ============================================================
# CONFIDENCE SCORE
# ─────────────────────────────────────────────────────────────
# Uses temperature-scaled softmax (T=1.5) to compensate for
# label_smoothing=0.1 used during training.
# Only applied over the VALID indices for the selected plant.
# ============================================================
def get_confidence(scores: np.ndarray, best_idx: int) -> float:
    # scores = softmax probabilities over the filtered plant subset only.
    # Re-normalize within the subset so the best class gets a realistic
    # confidence rather than the diluted all-65-class probability.
    # e.g. if tomato late blight scores 0.62 out of 65 classes but
    # tomato subset sums to 0.75, confidence = 0.62/0.75 = 83%.
    total = float(scores.sum())
    if total < 1e-8:
        return float(scores[best_idx]) * 100.0
    return float(scores[best_idx] / total) * 100.0


# ============================================================
# GRAD-CAM  (Integrated Gradients saliency)
# ─────────────────────────────────────────────────────────────
# Uses Integrated Gradients rather than standard Grad-CAM
# because EfficientNetB3's final conv layer output is spatially
# coarse (10×10) — IG produces a smoother, more accurate
# per-pixel attribution map.
# ============================================================
def _model_predict(x: np.ndarray) -> np.ndarray:
    """Single inference call that works for both Keras models and
    _SavedModelWrapper. Returns numpy array of shape (1, num_classes)."""
    return keras_model.predict(x, verbose=0)


def generate_gradcam(original_image: Image.Image,
                     processed_image: np.ndarray,
                     predicted_index: int):
    """
    Occlusion-based saliency map — works with ANY model wrapper including
    TF SavedModel signatures that don't support GradientTape.

    Slides a grey patch across the image in a coarse grid, measures how
    much each patch drops the target class score, and produces a heatmap
    where high values = regions the model relies on most.

    Grid: 20×20 patches on a 300×300 image → 15px patches, 400 forward
    passes total. ~8-12 seconds on CPU, much finer resolution.
    """
    try:
        h, w    = MODEL_INPUT_SIZE          # (300, 300)
        grid    = 20                         # 20×20 grid — finer resolution
        patch_h = h // grid                  # 15px
        patch_w = w // grid                  # 15px

        img_arr  = processed_image[0]        # (300, 300, 3) float32
        baseline_score = float(
            _model_predict(processed_image)[0][predicted_index]
        )
        # Use per-channel mean as occlusion — neutral wrt EfficientNet preprocessing
        occlusion_fill = np.mean(img_arr, axis=(0, 1), keepdims=True)  # (1,1,3)

        heatmap = np.zeros((grid, grid), dtype=np.float32)

        # Batch one full row at a time — grid forward passes instead of grid² 
        for row in range(grid):
            batch = []
            for col in range(grid):
                occluded = img_arr.copy()
                r0, r1   = row * patch_h, (row + 1) * patch_h
                c0, c1   = col * patch_w, (col + 1) * patch_w
                occluded[r0:r1, c0:c1, :] = occlusion_fill
                batch.append(occluded)
            batch_arr = np.stack(batch, axis=0)  # (grid, H, W, 3)
            scores    = _model_predict(batch_arr)[:, predicted_index]  # (grid,)
            for col, score in enumerate(scores):
                heatmap[row, col] = max(baseline_score - float(score), 0.0)

        # Percentile-based contrast stretch — suppress low-importance noise
        if heatmap.max() > 1e-8:
            p_low  = np.percentile(heatmap, 60)
            p_high = heatmap.max()
            heatmap = np.clip(heatmap - p_low, 0, p_high - p_low)
            if heatmap.max() > 1e-8:
                heatmap = heatmap / heatmap.max()

        # Resize to original image size
        heatmap_uint8   = np.uint8(255 * heatmap)
        heatmap_resized = cv2.resize(heatmap_uint8, MODEL_INPUT_SIZE,
                                     interpolation=cv2.INTER_CUBIC)
        # Smooth for nicer visualisation
        heatmap_resized = cv2.GaussianBlur(heatmap_resized, (21, 21), 0)

        colored          = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        colored          = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        original_resized = np.array(
            original_image.resize(MODEL_INPUT_SIZE), dtype=np.uint8
        )
        # Blend: show original clearly but tint hot regions strongly
        heatmap_norm = heatmap_resized.astype(np.float32) / 255.0
        alpha        = 0.35 + 0.45 * heatmap_norm[..., np.newaxis]  # more overlay on hot spots
        overlay = np.clip(
            (1 - alpha) * original_resized + alpha * colored, 0, 255
        ).astype(np.uint8)

        os.makedirs("static/gradcam", exist_ok=True)
        filename = f"gradcam_{uuid.uuid4().hex[:10]}.jpg"
        Image.fromarray(overlay).save(f"static/gradcam/{filename}")
        print(f"✅ GradCAM saved: {filename}")
        return f"gradcam/{filename}"

    except Exception as e:
        print(f"⚠️  GradCAM error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================
# DISEASE NAME FORMATTER
# ============================================================
def format_disease_name(raw: str) -> str:
    for prefix in ('plant_', 'rice_', 'wheat_', 'mango_'):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    if '___' in raw:
        raw = raw.split('___')[-1]
    return raw.replace('_', ' ').strip().title()


# ============================================================
# TREATMENT LOOKUP
# ============================================================
def _normalize_key(k: str) -> str:
    """Lowercase + replace spaces, hyphens, dots with underscores for matching."""
    return k.lower().replace(' ', '_').replace('-', '_').replace('.', '_')

# Build a normalized → original key map once at startup
_treatment_key_map = {_normalize_key(k): k for k in treatment_data.keys()}

def get_treatment(lookup_key: str, lang: str) -> dict:
    # CLASS_NAMES use lowercase + underscores; treatment_database.json keys
    # may have spaces, mixed case, or different separators.
    # Normalize both sides before matching.
    actual_key = _treatment_key_map.get(_normalize_key(lookup_key), lookup_key)
    raw = treatment_data.get(actual_key, {})
    if not raw:
        print(f"⚠️  No treatment found for '{lookup_key}' "
              f"(normalized: '{_normalize_key(lookup_key)}')")
    return {
        "symptoms":  raw.get(f"symptoms_{lang}",  raw.get("symptoms_en",  raw.get("symptoms",  ""))),
        "treatment": raw.get(f"treatment_{lang}", raw.get("treatment_en", raw.get("treatment", ""))),
    }


# ============================================================
# QUESTIONNAIRE HELPERS
# ============================================================
def get_questions_for_plant(plant: str) -> list:
    key = _resolve_plant_key(plant)
    if key in PLANTS_WITH_CONDITIONS:
        return plant_conditions[key]["questions"]
    return general_questions.get("general", [])


def build_answers_dict(plant: str, form_data) -> dict:
    """
    Returns a dict of {question_id: english_option_value}.
    The form posts whatever option text was displayed (English or Malayalam).
    We map it back to the English value so diagnostic rules always match correctly.
    """
    key = _resolve_plant_key(plant)
    if key in PLANTS_WITH_CONDITIONS:
        questions = plant_conditions[key]["questions"]
        answers = {}
        for i, q in enumerate(questions, start=1):
            posted_val = form_data.get(f"q{i}", "")
            # Map Malayalam option back to English if needed
            options_en = q.get("options_en", [])
            options_ml = q.get("options_ml", [])
            english_val = posted_val  # default: already English
            if posted_val in options_ml:
                ml_idx = options_ml.index(posted_val)
                if ml_idx < len(options_en):
                    english_val = options_en[ml_idx]
            answers[q.get("id", f"q{i}")] = english_val
        return answers
    general_ids = ["sunlight", "watering", "soil", "insects", "affected_part"]
    questions   = general_questions.get("general", [])
    return {
        (general_ids[i-1] if i-1 < len(general_ids) else f"q{i}"): form_data.get(f"q{i}", "")
        for i, _ in enumerate(questions, start=1)
    }


def match_diagnostic_rules(plant: str, answers: dict, lang: str = None):
    key = _resolve_plant_key(plant)
    if key not in PLANTS_WITH_CONDITIONS:
        return None, None
    if lang is None:
        lang = session.get('lang', 'en')
    rules        = plant_conditions[key].get("diagnostic_rules", [])
    ideal        = plant_conditions[key].get("ideal_conditions", {})
    alternative_cause = None

    alt_cause_en = None
    alt_cause_ml = None
    for rule in rules:
        condition = rule.get("condition", {})
        if all(answers.get(k) == v for k, v in condition.items()):
            alt_cause_en = rule.get("alternative_cause_en", "")
            alt_cause_ml = rule.get("alternative_cause_ml", alt_cause_en)
            alternative_cause = alt_cause_en  # kept for backward compat
            break

    if alt_cause_en is None:
        return None, None

    # Build ideal conditions comparison — explain WHY the answer
    # suggests an alternative cause by comparing user answers to ideal.
    # Each question id maps to the ideal value stored in plant_conditions.
    IDEAL_LABELS_EN = {
        "sunlight": "Sunlight",
        "watering": "Watering",
        "soil":     "Soil",
        "insects":  "Insects",
        "affected_part": "Affected part",
    }
    IDEAL_LABELS_ML = {
        "sunlight": "സൂര്യപ്രകാശം",
        "watering": "ജലസേചനം",
        "soil":     "മണ്ണ്",
        "insects":  "കീടങ്ങൾ",
        "affected_part": "ബാധിത ഭാഗം",
    }
    # Build option lookup for this plant: {qid: {en_option: ml_option}}
    plant_questions = plant_conditions[key].get("questions", [])
    en_to_ml_options = {}
    for q in plant_questions:
        qid = q.get("id", "")
        opts_en = q.get("options_en", [])
        opts_ml = q.get("options_ml", [])
        en_to_ml_options[qid] = dict(zip(opts_en, opts_ml))

    # labels dict kept for reference

    # Ideal value translations from plant_conditions ideal_conditions
    # These are free-text strings — translate common patterns
    IDEAL_VALUES_ML_COMMON = {
        "Full sun (6-8 hours/day)":                        "പൂർണ്ണ സൂര്യൻ (6-8 മണിക്കൂർ/ദിവസം)",
        "Full sun (8+ hours/day)":                         "പൂർണ്ണ സൂര്യൻ (8+ മണിക്കൂർ/ദിവസം)",
        "Full sun (7-8 hours/day)":                        "പൂർണ്ണ സൂര്യൻ (7-8 മണിക്കൂർ/ദിവസം)",
        "Every 2-3 days, consistent moisture":             "2-3 ദിവസത്തിലൊരിക്കൽ, ഒരേ ഈർപ്പം",
        "Every 2-3 days, avoid waterlogging":              "2-3 ദിവസത്തിലൊരിക്കൽ, വെള്ളക്കെട്ട് ഒഴിവാക്കുക",
        "Every 3-4 days, avoid waterlogging":              "3-4 ദിവസത്തിലൊരിക്കൽ, വെള്ളക്കെട്ട് ഒഴിവാക്കുക",
        "Every 7-10 days, low water needs":                "7-10 ദിവസത്തിലൊരിക്കൽ, കുറഞ്ഞ വെള്ളം",
        "Weekly (established trees), drought-tolerant":   "ആഴ്ചയിലൊരിക്കൽ (സ്ഥാപിത മരങ്ങൾ)",
        "Weekly deep watering":                            "ആഴ്ചയിലൊരിക്കൽ ആഴത്തിൽ നനയ്ക്കൽ",
        "Weekly deep watering, drought-tolerant once established": "ആഴ്ചയിലൊരിക്കൽ ആഴത്തിൽ നനയ്ക്കൽ",
        "Flooded/standing water (paddy) or moist soil (upland)": "വെള്ളക്കെട്ട് (നെൽകൃഷി) അല്ലെങ്കിൽ ഈർപ്പ മണ്ണ്",
        "Well-drained, moist loamy soil":                 "നല്ല നീർവാർച്ചയുള്ള, ഈർപ്പ ലോം മണ്ണ്",
        "Well-drained, loose sandy loam":                 "നല്ല നീർവാർച്ചയുള്ള, ഇളക്കമുള്ള മണൽ മണ്ണ്",
        "Well-drained, deep loamy soil":                  "നല്ല നീർവാർച്ചയുള്ള, ആഴമുള്ള ലോം മണ്ണ്",
        "Well-drained loamy soil, slightly alkaline":     "നല്ല നീർവാർച്ചയുള്ള ലോം മണ്ണ്, ആൽക്കലൈൻ",
        "Well-drained, slightly acidic loam":             "നല്ല നീർവാർച്ചയുള്ള, ആസിഡ് ലോം മണ്ണ്",
        "Well-drained, sandy loam or gravelly":           "നല്ല നീർവാർച്ചയുള്ള, മണൽ അല്ലെങ്കിൽ കല്ലുമണ്ണ്",
        "Well-drained, fertile loam":                    "നല്ല നീർവാർച്ചയുള്ള, ഫലഭൂയിഷ്ഠ ലോം",
        "Well-drained, rich sandy loam":                 "നല്ല നീർവാർച്ചയുള്ള, സമ്പന്ന മണൽ ലോം",
        "Heavy clay, water-retentive":                   "കനത്ത കളിമണ്ണ്, ജലം നിലനിർത്തുന്നത്",
        "20-27°C": "20-27°C", "15-20°C": "15-20°C",
        "24-30°C": "24-30°C", "25-35°C": "25-35°C",
        "15-25°C": "15-25°C", "18-24°C": "18-24°C",
        "15-30°C": "15-30°C", "18-32°C": "18-32°C",
        "18-30°C": "18-30°C",
    }

    conditions_comparison = []
    for qid, user_val_en in answers.items():
        if not user_val_en:
            continue
        ideal_val = ideal.get(qid)
        if ideal_val:
            conditions_comparison.append({
                "label_en":  IDEAL_LABELS_EN.get(qid, qid.title()),
                "label_ml":  IDEAL_LABELS_ML.get(qid, qid.title()),
                "ideal_en":  ideal_val,
                "ideal_ml":  IDEAL_VALUES_ML_COMMON.get(ideal_val, ideal_val),
                "actual_en": user_val_en,
                "actual_ml": en_to_ml_options.get(qid, {}).get(user_val_en, user_val_en),
            })

    return {
        "en": alt_cause_en,
        "ml": alt_cause_ml,
    }, {
        "ideal":      ideal,
        "comparison": conditions_comparison,
    }


def allowed_file(filename: str) -> bool:
    return ('.' in filename and
            filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS)


# ============================================================
# LANGUAGE
# ============================================================
@app.before_request
def set_default_language():
    if 'lang' not in session:
        session['lang'] = 'en'


# ============================================================
# ROUTES
# ============================================================
@app.route("/set_language/<lang>")
def set_language(lang):
    session['lang'] = lang
    return redirect(request.referrer or "/")


@app.route("/")
def home():
    return render_template("home.html", lang=session['lang'])


@app.route("/tips")
def planting_tips():
    return render_template("tips.html", lang=session['lang'])


@app.route("/select_plant")
def plant_select():
    return render_template("plants.html", lang=session['lang'])


@app.route("/upload/<plant>", methods=["GET", "POST"])
def upload_page(plant):
    if request.method == "POST":
        return predict()
    return render_template("upload.html", plant=plant, lang=session['lang'])


# ============================================================
# PREDICT
# ============================================================
@app.route("/predict", methods=["POST"])
def predict():
    selected_plant = request.form.get("plant", "").strip()
    file           = request.files.get("leaf_image")

    if not file or not file.filename:
        return render_template("error.html",
                               message="No file uploaded. Please select an image."), 400
    if not allowed_file(file.filename):
        return render_template("error.html",
                               message="Invalid file type. Please upload PNG, JPG, or WEBP."), 400

    try:
        image = Image.open(file).convert("RGB")

        os.makedirs("static/uploads", exist_ok=True)
        upload_filename = f"uploaded_{uuid.uuid4().hex[:8]}.jpg"
        image.save(f"static/uploads/{upload_filename}")
        image_path = f"uploads/{upload_filename}"

        processed_image = preprocess_image(image)

        raw_logits = keras_model.predict(processed_image, verbose=0)[0]  # shape: (65,)

        search_term   = PLANT_PREFIX_MAP.get(selected_plant.lower(),
                                              selected_plant.lower())
        valid_indices = [
            i for i, name in enumerate(CLASS_NAMES)
            if search_term in name.lower()
        ]

        if not valid_indices:
            return render_template("error.html",
                                   message=f"No classes found for plant: '{selected_plant}'. "
                                           f"Check PLANT_PREFIX_MAP in app.py."), 400

        valid_scores    = np.array([raw_logits[i] for i in valid_indices], dtype=np.float32)
        best_local_idx  = int(np.argmax(valid_scores))
        predicted_index = valid_indices[best_local_idx]
        confidence      = get_confidence(valid_scores, best_local_idx)
        raw_prediction  = CLASS_NAMES[predicted_index]
        disease_name    = format_disease_name(raw_prediction)

        # Determine tier first so we only run GradCAM when useful
        if "healthy" in disease_name.lower():
            tier = 'healthy'
        elif confidence >= TIER_HIGH:
            tier = 'high'
        elif confidence >= TIER_MEDIUM:
            tier = 'medium'
        else:
            tier = 'low'

        # Only generate GradCAM for high and medium confidence — it adds value
        # when the model is reasonably certain. Skip for low confidence and
        # healthy predictions to save computation time.
        if tier in ('high', 'medium'):
            gradcam_image = generate_gradcam(image, processed_image, predicted_index)
        else:
            gradcam_image = None

        session['last_result'] = {
            'lookup_key':        raw_prediction,
            'disease_name':      disease_name,
            'confidence':        round(confidence, 2),
            'image_path':        image_path,
            'gradcam_image':     gradcam_image,
            'plant':             selected_plant,
            'alternative_cause': None,
            'tier':              tier,
        }

        if tier == 'healthy':
            return redirect(url_for('show_result'))
        elif tier == 'high':
            return redirect(url_for('show_result'))
        elif tier == 'medium':
            return redirect(url_for('show_questionnaire'))
        else:
            return redirect(url_for('show_result'))

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return render_template("error.html",
                               message="Something went wrong during prediction. "
                                       "Please try again with a different image."), 500


# ============================================================
# QUESTIONNAIRE (Tier 2 only)
# ============================================================
@app.route("/questionnaire", methods=["GET"])
def show_questionnaire():
    res = session.get('last_result')
    if not res:
        return redirect("/")
    plant     = res['plant']
    questions = get_questions_for_plant(plant)
    return render_template(
        "questionnaire.html",
        lang=session['lang'],
        plant=plant,
        disease=res['disease_name'],
        confidence=res['confidence'],
        questions=questions,
    )


@app.route("/questions", methods=["POST"])
def process_questions():
    res = session.get('last_result')
    if not res:
        return redirect("/")
    plant             = request.form.get("plant", res.get('plant', ''))
    answers                       = build_answers_dict(plant, request.form)
    lang_for_rules                = session.get('lang', 'en')
    alternative_cause, conditions = match_diagnostic_rules(plant, answers, lang=lang_for_rules)

    session['last_result'] = {**res,
                               'alternative_cause': alternative_cause,  # now a dict {en, ml}
                               'conditions':        conditions,
                               'answers':           answers}
    return redirect(url_for('show_result'))


# ============================================================
# RESULT
# ============================================================
@app.route("/result")
def show_result():
    lang = session['lang']
    res  = session.get('last_result')
    if not res:
        return redirect("/")

    confidence = res['confidence']
    tier       = res.get('tier', 'high')

    treatment_info = get_treatment(res['lookup_key'], lang)
    _raw_key       = _treatment_key_map.get(_normalize_key(res['lookup_key']), res['lookup_key'])
    raw_info       = treatment_data.get(_raw_key, {})

    if "healthy" in res['disease_name'].lower():
        prediction_text = ("Plant is healthy 🌱" if lang == 'en'
                           else "സസ്യം ആരോഗ്യകരമാണ് 🌱")
    elif lang == 'ml':
        prediction_text = raw_info.get("common_name_ml", res['disease_name'])
    else:
        prediction_text = res['disease_name']

    show_low_conf_warning = (tier == 'low')
    show_nutrients        = (tier == 'low')
    # Medium tier: show alternative cause AND treatment together
    _alt               = res.get('alternative_cause') if tier == 'medium' else None
    if isinstance(_alt, dict):
        alternative_cause = _alt.get(f'en') if lang == 'en' else _alt.get('ml', _alt.get('en', ''))
    else:
        alternative_cause = _alt  # backward compat with old session data
    conditions_info       = res.get('conditions')        if tier == 'medium' else None
    # Always show treatment for disease predictions (all tiers)
    show_treatment        = ("healthy" not in res['disease_name'].lower())
    nutrients             = list(nutrient_data.values()) if show_nutrients else []

    return render_template(
        "result.html",
        lang=lang,
        prediction=prediction_text,
        confidence=confidence,
        tier=tier,
        treatment=treatment_info,
        image=res['image_path'],
        gradcam_image=res['gradcam_image'],
        alternative_cause=alternative_cause,
        conditions_info=conditions_info,
        show_low_conf_warning=show_low_conf_warning,
        show_nutrients=show_nutrients,
        show_treatment=show_treatment,
        nutrients=nutrients,
    )


# ============================================================
# SERVICE WORKER
# ============================================================
@app.route('/sw.js')
def serve_sw():
    return send_from_directory('static', 'sw.js', mimetype='application/javascript')


# ============================================================
# ERROR HANDLERS
# ============================================================
@app.errorhandler(413)
def file_too_large(e):
    return render_template("error.html",
                           message="File too large. Maximum upload size is 10 MB."), 413

@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", message="Page not found."), 404

@app.errorhandler(500)
def server_error(e):
    return render_template("error.html", message="Internal server error."), 500


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true")

    