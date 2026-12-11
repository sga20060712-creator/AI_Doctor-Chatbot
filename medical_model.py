from __future__ import annotations

from collections import UserList
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import sklearn.compose._column_transformer as _ct_module
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
import torch
from torch import nn
from torchvision import models, transforms


SCREENING_NOTICE = (
    "AI screening support only — this output is not a clinical diagnosis and must not "
    "replace evaluation by a qualified healthcare professional."
)

ALLOWED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
}

IMAGE_INPUT_SIZE = 112
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_CONFIDENCE_THRESHOLD = max(0.0, min(1.0, float(os.getenv("IMAGE_CONFIDENCE_THRESHOLD", "0.10"))))
TEXT_CONFIDENCE_THRESHOLD = max(0.0, min(1.0, float(os.getenv("TEXT_CONFIDENCE_THRESHOLD", "0.15"))))

NON_CLINICAL_IMAGE_LABELS = {
    "pathmnist__background",
}

ORGANAMNIST_ORGAN_NAMES = {
    "bladder": "Bladder",
    "femur-left": "Bone (Femur)",
    "femur-right": "Bone (Femur)",
    "heart": "Heart",
    "kidney-left": "Kidney",
    "kidney-right": "Kidney",
    "liver": "Liver",
    "lung-left": "Lungs",
    "lung-right": "Lungs",
    "pancreas": "Pancreas",
    "spleen": "Spleen",
}

DOMAIN_LABELS = {
    "pneumoniamnist": "Chest X-Ray (PneumoniaMNIST)",
    "dermamnist": "Dermatology / Skin Lesion (DermaMNIST)",
    "octmnist": "Retinal OCT Scan (OCTMNIST)",
    "retinamnist": "Retinal Fundus (RetinaMNIST)",
    "breastmnist": "Breast Ultrasound (BreastMNIST)",
    "bloodmnist": "Blood Cell Microscopy (BloodMNIST)",
    "organamnist": "Abdominal CT / Organ Scan (OrganAMNIST)",
    "pathmnist": "Histopathology (PathMNIST)",
}

ORGAN_LABELS = {
    "pneumoniamnist": "Lungs",
    "dermamnist": "Skin",
    "octmnist": "Eye / Retina",
    "retinamnist": "Eye / Retina",
    "breastmnist": "Breast",
    "bloodmnist": "Blood",
    "organamnist": "Abdomen / Organ CT",
    "pathmnist": "Colon",
}

RETINA_GRADE_NAMES = {
    "0": "No Diabetic Retinopathy",
    "1": "Mild Non-Proliferative Diabetic Retinopathy",
    "2": "Moderate Non-Proliferative Diabetic Retinopathy",
    "3": "Severe Non-Proliferative Diabetic Retinopathy",
    "4": "Proliferative Diabetic Retinopathy",
}

NORMAL_IMAGE_RAW_LABELS = {
    "pneumoniamnist__normal",
    "octmnist__normal",
    "retinamnist__0",
    "breastmnist__normal,_benign",
    "pathmnist__normal_colon_mucosa",
}

TABULAR_PANEL_INFO = {
    "heart_clinical": {
        "title": "Heart Clinical Panel",
        "organ": "Heart",
        "normal_classes": {"no_disease"},
        "class_labels": {
            "disease_present": "Cardiovascular Disease Detected",
            "no_disease": "Normal (No Heart Disease Detected)",
        },
        "keywords": (
            "heart", "cardiac", "cardiology", "chest pain", "cholesterol", "chol",
            "trestbps", "thalach", "exang", "oldpeak", "restecg", "thal", "angina",
        ),
    },
    "liver_blood": {
        "title": "Liver Blood Panel",
        "organ": "Liver",
        "normal_classes": {"2"},
        "class_labels": {
            "1": "Liver Disease Detected",
            "2": "Normal (No Liver Disease Detected)",
        },
        "keywords": (
            "liver", "hepatic", "bilirubin", "alkphos", "sgpt", "sgot", "alt",
            "ast", "albumin", "a/g", "protein", "tb", "db",
        ),
    },
    "kidney_clinical": {
        "title": "Kidney Clinical Panel",
        "organ": "Kidney",
        "normal_classes": {"notckd"},
        "class_labels": {
            "ckd": "Chronic Kidney Disease (CKD)",
            "notckd": "Normal (No Chronic Kidney Disease)",
        },
        "keywords": (
            "kidney", "renal", "ckd", "creatinine", "urea", "hemoglobin", "hemo",
            "specific gravity", "grf", "egfr", "gfr", "hypertension", "htn", "stage",
        ),
    },
}


class ModelLoadError(RuntimeError):
    """Raised when a model file or manifest is missing, unreadable, or mismatched."""


class InvalidInputError(ValueError):
    """Raised when user-supplied image or clinical text input cannot be validated."""


# ---------------------------------------------------------------------------
# Unified Medical Image Model (EfficientNetV2-S + DiagnosticExtractor + Head)
# ---------------------------------------------------------------------------
class DiagnosticExtractor(nn.Module):
    def __init__(self, in_channels: int = 1280):
        super().__init__()
        self.branch1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, bias=False)
        self.branch2 = nn.Conv2d(
            in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.SiLU(inplace=True)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        out = self.act(self.bn(out))
        out = out * self.se(out)
        avg_out = torch.mean(out, dim=1, keepdim=True)
        max_out, _ = torch.max(out, dim=1, keepdim=True)
        spatial_weight = self.spatial(torch.cat([avg_out, max_out], dim=1))
        return x + (out * spatial_weight)


class UnifiedMedicalNet(nn.Module):
    def __init__(self, num_classes: int = 48):
        super().__init__()
        self.features = models.efficientnet_v2_s(weights=None).features
        self.diagnostic_extractor = DiagnosticExtractor(1280)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, 512),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.diagnostic_extractor(x)
        return self.head(x)


def _ensure_sklearn_unpickle_compat() -> None:
    """Provide compatibility shims when loading scikit-learn 1.6.1 pickles on newer versions."""
    if not hasattr(_ct_module, "_RemainderColsList"):
        class _RemainderColsList(UserList):
            pass

        _ct_module._RemainderColsList = _RemainderColsList


def _patch_loaded_pipeline(pipeline: Any) -> Any:
    """Patch known cross-version attribute renames in unpickled sklearn pipelines."""
    pre = getattr(pipeline, "named_steps", {}).get("preprocessor")
    if pre is not None:
        for _, transformer, _ in getattr(pre, "transformers_", []):
            if hasattr(transformer, "named_steps"):
                for step in transformer.named_steps.values():
                    if isinstance(step, SimpleImputer) and not hasattr(step, "_fill_dtype"):
                        step._fill_dtype = getattr(step, "_fit_dtype", object)
    return pipeline


def _format_image_label(raw_label: str) -> tuple[str, str, str, bool]:
    """Convert raw manifest class string into (domain_name, organ_name, condition_name, is_normal)."""
    if "__" in raw_label:
        domain_key, cond_key = raw_label.split("__", 1)
    else:
        domain_key, cond_key = "medical", raw_label

    domain_name = DOMAIN_LABELS.get(domain_key, domain_key.replace("_", " ").title())
    organ_name = ORGAN_LABELS.get(domain_key, domain_key.replace("_", " ").title())
    is_normal = raw_label in NORMAL_IMAGE_RAW_LABELS or domain_key == "organamnist"

    if domain_key == "organamnist":
        organ_name = ORGANAMNIST_ORGAN_NAMES.get(cond_key, organ_name)
        condition_name = "Normal"
    elif domain_key == "retinamnist" and cond_key in RETINA_GRADE_NAMES:
        condition_name = RETINA_GRADE_NAMES[cond_key]
    elif domain_key == "breastmnist" and cond_key == "normal,_benign":
        condition_name = "Normal / Benign"
    else:
        cleaned = cond_key.replace("_", " ").replace(",", ", ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        condition_name = cleaned[:1].upper() + cleaned[1:] if cleaned else raw_label
    return domain_name, organ_name, condition_name, is_normal


def _format_tabular_label(panel: str, raw_label: str) -> tuple[str, str, bool]:
    panel_info = TABULAR_PANEL_INFO.get(panel, {})
    organ_name = panel_info.get("organ", panel.replace("_", " ").title())
    is_normal = str(raw_label) in panel_info.get("normal_classes", set())
    condition_name = panel_info.get("class_labels", {}).get(
        str(raw_label), str(raw_label).replace("_", " ").title()
    )
    return organ_name, condition_name, is_normal


class ModelRegistry:
    """Holds pre-loaded image and clinical tabular models from `model/`."""

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = (model_dir or (Path(__file__).parent / "model")).resolve()
        self.image_model: UnifiedMedicalNet | None = None
        self.idx_to_class: dict[int, str] = {}
        self.image_val_acc: float | None = None
        self.image_error: str | None = None

        self.tabular_models: dict[str, dict[str, Any]] = {}
        self.tabular_errors: dict[str, str] = {}
        self.tabular_manifest_error: str | None = None

        self._image_transform = transforms.Compose(
            [
                transforms.Resize(
                    (IMAGE_INPUT_SIZE, IMAGE_INPUT_SIZE),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

        self._load_all()

    def _load_all(self) -> None:
        self._load_image_model()
        self._load_tabular_models()

    def _load_image_model(self) -> None:
        ckpt_path = self.model_dir / "fast_unified_medical_model.pth"
        manifest_path = self.model_dir / "labels_manifest.json"

        manifest_idx_to_class: dict[int, str] | None = None
        if manifest_path.is_file():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                raw_map = manifest_data.get("idx_to_class")
                if not isinstance(raw_map, dict) or not raw_map:
                    raise ModelLoadError("labels_manifest.json is missing 'idx_to_class'.")
                manifest_idx_to_class = {int(k): str(v) for k, v in raw_map.items()}
            except (OSError, ValueError, TypeError) as exc:
                self.image_error = f"Invalid labels_manifest.json: {exc}"
                return

        if not ckpt_path.is_file():
            self.image_error = f"Missing image checkpoint at {ckpt_path.name}."
            return

        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            self.image_error = f"Unable to read image checkpoint {ckpt_path.name}: {exc}"
            return

        if not isinstance(ckpt, dict):
            self.image_error = (
                f"Unexpected checkpoint format in {ckpt_path.name}; expected a metadata dictionary."
            )
            return

        state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
        if not isinstance(state_dict, dict) or not state_dict:
            self.image_error = (
                f"Checkpoint {ckpt_path.name} is missing 'model_state_dict'."
            )
            return

        raw_ckpt_classes = ckpt.get("idx_to_class")
        if isinstance(raw_ckpt_classes, dict) and raw_ckpt_classes:
            try:
                ckpt_idx_to_class = {int(k): str(v) for k, v in raw_ckpt_classes.items()}
            except (ValueError, TypeError) as exc:
                self.image_error = f"Invalid 'idx_to_class' keys in {ckpt_path.name}: {exc}"
                return
        elif manifest_idx_to_class is not None:
            ckpt_idx_to_class = manifest_idx_to_class
        else:
            self.image_error = (
                f"Neither {ckpt_path.name} nor labels_manifest.json provides 'idx_to_class'."
            )
            return

        if manifest_idx_to_class is not None and manifest_idx_to_class != ckpt_idx_to_class:
            self.image_error = (
                "Mismatch between labels_manifest.json and fast_unified_medical_model.pth class mappings."
            )
            return

        num_classes = int(ckpt.get("num_classes") or len(ckpt_idx_to_class))
        if num_classes != len(ckpt_idx_to_class):
            self.image_error = (
                f"Checkpoint class count ({num_classes}) does not match label mapping length "
                f"({len(ckpt_idx_to_class)})."
            )
            return

        try:
            model = UnifiedMedicalNet(num_classes=num_classes)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
        except RuntimeError as exc:
            self.image_error = (
                f"Checkpoint weights in {ckpt_path.name} do not match the expected model architecture: {exc}"
            )
            return

        self.image_model = model
        self.idx_to_class = ckpt_idx_to_class
        val_acc = ckpt.get("best_val_acc")
        self.image_val_acc = float(val_acc) if val_acc is not None else None

    def _load_tabular_models(self) -> None:
        manifest_path = self.model_dir / "csv_models_manifest.json"
        if not manifest_path.is_file():
            self.tabular_manifest_error = "Missing csv_models_manifest.json in model/."
            return

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.tabular_manifest_error = f"Unable to parse csv_models_manifest.json: {exc}"
            return

        if not isinstance(manifest, dict) or not manifest:
            self.tabular_manifest_error = "csv_models_manifest.json is empty or invalid."
            return

        _ensure_sklearn_unpickle_compat()

        for panel_name, meta in manifest.items():
            if not isinstance(meta, dict):
                self.tabular_errors[panel_name] = "Invalid manifest entry."
                continue

            model_file = meta.get("model_file")
            if not model_file:
                self.tabular_errors[panel_name] = "Manifest entry is missing 'model_file'."
                continue

            model_path = self.model_dir / str(model_file)
            if not model_path.is_file():
                self.tabular_errors[panel_name] = f"Missing model file '{model_file}'."
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", InconsistentVersionWarning)
                    bundle = joblib.load(model_path)
            except Exception as exc:
                self.tabular_errors[panel_name] = f"Failed to load '{model_file}': {exc}"
                continue

            if not isinstance(bundle, dict):
                self.tabular_errors[panel_name] = (
                    f"Model '{model_file}' has an unexpected format (expected dictionary bundle)."
                )
                continue

            missing_keys = [
                key for key in ("pipeline", "feature_columns", "class_map") if key not in bundle
            ]
            if missing_keys:
                self.tabular_errors[panel_name] = (
                    f"Model '{model_file}' is missing required keys: {', '.join(missing_keys)}."
                )
                continue

            pipeline = _patch_loaded_pipeline(bundle["pipeline"])
            feature_columns = list(bundle["feature_columns"])
            manifest_features = list(meta.get("features") or [])
            if manifest_features and feature_columns != manifest_features:
                self.tabular_errors[panel_name] = (
                    f"Feature mismatch between csv_models_manifest.json and '{model_file}'."
                )
                continue

            class_map = {int(k): str(v) for k, v in bundle["class_map"].items()}
            cat_categories = _extract_categorical_categories(pipeline)

            self.tabular_models[panel_name] = {
                "panel": panel_name,
                "title": TABULAR_PANEL_INFO.get(panel_name, {}).get(
                    "title", panel_name.replace("_", " ").title()
                ),
                "pipeline": pipeline,
                "feature_columns": feature_columns,
                "class_map": class_map,
                "accuracy": bundle.get("accuracy", meta.get("test_accuracy")),
                "cat_categories": cat_categories,
                "num_columns": _extract_numeric_columns(pipeline),
                "cat_columns": list(cat_categories.keys()),
            }

    def status(self) -> dict[str, Any]:
        return {
            "image_ready": self.image_model is not None,
            "image_error": self.image_error,
            "image_classes": len(self.idx_to_class),
            "tabular_ready": bool(self.tabular_models),
            "tabular_panels": list(self.tabular_models.keys()),
            "tabular_errors": self.tabular_errors,
            "tabular_manifest_error": self.tabular_manifest_error,
        }


def _extract_numeric_columns(pipeline: Any) -> set[str]:
    pre = getattr(pipeline, "named_steps", {}).get("preprocessor")
    if pre is None:
        return set()
    for name, _, cols in getattr(pre, "transformers_", []):
        if name == "num":
            return set(cols)
    return set()


def _extract_categorical_categories(pipeline: Any) -> dict[str, list[str]]:
    pre = getattr(pipeline, "named_steps", {}).get("preprocessor")
    if pre is None:
        return {}
    result: dict[str, list[str]] = {}
    for name, trans, cols in getattr(pre, "transformers_", []):
        if name == "cat" and hasattr(trans, "named_steps"):
            ohe = trans.named_steps.get("onehot")
            categories = getattr(ohe, "categories_", None)
            if categories is not None:
                for col, cats in zip(cols, categories):
                    result[str(col)] = [str(c) for c in cats]
    return result


# ---------------------------------------------------------------------------
# Image preprocessing (resolution, aspect ratio, bit-depth, background color)
# ---------------------------------------------------------------------------
def _to_uint8_rgb(image: Image.Image) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Normalize arbitrary PIL image modes (16-bit, grayscale, RGBA, CMYK) to uint8 RGB."""
    image = ImageOps.exif_transpose(image)

    if getattr(image, "is_animated", False):
        image.seek(0)

    if image.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
        arr = np.asarray(image, dtype=np.float32)
        min_val = float(np.nanmin(arr))
        max_val = float(np.nanmax(arr))
        if max_val > min_val:
            arr = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            arr = np.zeros_like(arr)
        uint8_gray = np.clip(arr, 0, 255).astype(np.uint8)
        rgb = np.stack([uint8_gray, uint8_gray, uint8_gray], axis=-1)
        bg = _estimate_border_color(rgb)
        return rgb, bg

    if image.mode in {"RGBA", "LA", "PA"}:
        rgba = image.convert("RGBA")
        arr = np.asarray(rgba)
        alpha = arr[:, :, 3]
        opaque = arr[alpha > 200, :3]
        if opaque.size > 0:
            # Estimate opaque edge color so transparent background blends seamlessly
            h, w, _ = arr.shape
            edge_mask = np.zeros((h, w), dtype=bool)
            edge_mask[:2, :] = True
            edge_mask[-2:, :] = True
            edge_mask[:, :2] = True
            edge_mask[:, -2:] = True
            opaque_edges = arr[edge_mask & (alpha > 200), :3]
            if opaque_edges.size > 0:
                bg_tuple = tuple(int(v) for v in np.median(opaque_edges, axis=0))
            else:
                bg_tuple = (0, 0, 0)
        else:
            bg_tuple = (0, 0, 0)
        background = Image.new("RGB", rgba.size, bg_tuple)
        background.paste(rgba, mask=rgba.split()[3])
        rgb = np.asarray(background, dtype=np.uint8)
        return rgb, bg_tuple

    rgb_img = image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    return rgb, _estimate_border_color(rgb)


def _estimate_border_color(rgb: np.ndarray) -> tuple[int, int, int]:
    h, w, _ = rgb.shape
    pad_h = max(1, min(4, h // 10))
    pad_w = max(1, min(4, w // 10))
    corners = np.concatenate(
        [
            rgb[:pad_h, :pad_w].reshape(-1, 3),
            rgb[:pad_h, -pad_w:].reshape(-1, 3),
            rgb[-pad_h:, :pad_w].reshape(-1, 3),
            rgb[-pad_h:, -pad_w:].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(corners, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _trim_uniform_borders(rgb: np.ndarray, bg_color: tuple[int, int, int]) -> tuple[np.ndarray, bool]:
    """Crop uniform solid margins (e.g. white/black scanner borders) when clearly present."""
    h, w, _ = rgb.shape
    if h < 16 or w < 16:
        return rgb, False

    bg = np.array(bg_color, dtype=np.int16)
    corner_samples = np.array(
        [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], dtype=np.int16
    )
    corner_match = np.max(np.abs(corner_samples - bg), axis=1) <= 24
    if int(corner_match.sum()) < 2:
        return rgb, False

    diff = np.max(np.abs(rgb.astype(np.int16) - bg), axis=2)
    fg_mask = diff > 18
    ys, xs = np.where(fg_mask)
    if ys.size == 0 or xs.size == 0:
        return rgb, False

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Add a small 2% breathing margin around detected anatomy
    margin_y = max(1, int(round((y1 - y0) * 0.02)))
    margin_x = max(1, int(round((x1 - x0) * 0.02)))
    y0 = max(0, y0 - margin_y)
    y1 = min(h, y1 + margin_y)
    x0 = max(0, x0 - margin_x)
    x1 = min(w, x1 + margin_x)

    area_ratio = ((y1 - y0) * (x1 - x0)) / float(h * w)
    if area_ratio < 0.15 or (y0 == 0 and x0 == 0 and y1 == h and x1 == w):
        return rgb, False

    return rgb[y0:y1, x0:x1], True


def _pad_to_square(rgb: np.ndarray, pad_color: tuple[int, int, int]) -> tuple[Image.Image, bool]:
    """Preserve aspect ratio for non-square X-ray/MRI images by padding to a square."""
    h, w, _ = rgb.shape
    pil_img = Image.fromarray(rgb)
    if h == w:
        return pil_img, False
    side = max(h, w)
    square = Image.new("RGB", (side, side), pad_color)
    offset_x = (side - w) // 2
    offset_y = (side - h) // 2
    square.paste(pil_img, (offset_x, offset_y))
    return square, True


# ---------------------------------------------------------------------------
# Tabular / Clinical Text Parsing & Preprocessing
# ---------------------------------------------------------------------------
HEART_SYNONYMS: dict[str, tuple[str, ...]] = {
    "age": ("age", "patient age", "yrs", "years old"),
    "sex": ("sex", "gender"),
    "cp": ("cp", "chest pain", "chest pain type", "chest_pain"),
    "trestbps": (
        "trestbps", "resting bp", "resting blood pressure", "blood pressure", "bp", "sbp", "systolic bp",
    ),
    "chol": ("chol", "cholesterol", "serum cholesterol", "total cholesterol"),
    "fbs": ("fbs", "fasting blood sugar", "fasting sugar", "blood sugar"),
    "restecg": ("restecg", "resting ecg", "resting electrocardiographic", "ecg", "ekg"),
    "thalach": ("thalach", "max heart rate", "maximum heart rate", "heart rate", "max hr", "hr"),
    "exang": ("exang", "exercise induced angina", "exercise angina", "angina"),
    "oldpeak": ("oldpeak", "st depression", "st_depression"),
    "slope": ("slope", "st slope", "peak exercise st"),
    "ca": ("ca", "major vessels", "vessels", "num vessels", "fluoroscopy"),
    "thal": ("thal", "thalassemia", "thallium"),
}

LIVER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Age": ("age", "patient age"),
    "Gender": ("gender", "sex"),
    "TB": ("tb", "total bilirubin", "bilirubin total", "t. bilirubin", "bilirubin"),
    "DB": ("db", "direct bilirubin", "conjugated bilirubin", "d. bilirubin"),
    "Alkphos": ("alkphos", "alkaline phosphatase", "alk phos", "alp"),
    "Sgpt": ("sgpt", "alt", "alamine aminotransferase", "alanine aminotransferase"),
    "Sgot": ("sgot", "ast", "aspartate aminotransferase"),
    "TP": ("tp", "total proteins", "total protein", "protein"),
    "ALB": ("alb", "albumin", "serum albumin"),
    "A/G Ratio": ("a/g ratio", "a/g", "ag ratio", "albumin globulin ratio", "albumin/globulin ratio"),
}

KIDNEY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "bp (Diastolic)": ("bp (diastolic)", "bp diastolic", "diastolic bp", "diastolic", "bp"),
    "bp limit": ("bp limit", "blood pressure limit"),
    "sg": ("sg", "specific gravity"),
    "al": ("al", "albumin", "urine albumin"),
    "rbc": ("rbc", "red blood cells", "urine rbc"),
    "su": ("su", "sugar", "urine sugar"),
    "pc": ("pc", "pus cell", "pus cells"),
    "pcc": ("pcc", "pus cell clumps"),
    "ba": ("ba", "bacteria"),
    "bgr": ("bgr", "blood glucose random", "blood glucose", "random glucose", "glucose"),
    "bu": ("bu", "blood urea", "urea", "bun"),
    "sod": ("sod", "sodium", "na"),
    "sc": ("sc", "serum creatinine", "creatinine"),
    "pot": ("pot", "potassium", "k"),
    "hemo": ("hemo", "hemoglobin", "haemoglobin", "hb", "hgb"),
    "pcv": ("pcv", "packed cell volume", "hematocrit", "hct"),
    "rbcc": ("rbcc", "rbc count", "red blood cell count"),
    "wbcc": ("wbcc", "wbc count", "white blood cell count", "wbc"),
    "htn": ("htn", "hypertension", "high blood pressure"),
    "dm": ("dm", "diabetes mellitus", "diabetes"),
    "cad": ("cad", "coronary artery disease", "coronary disease"),
    "appet": ("appet", "appetite"),
    "pe": ("pe", "pedal edema", "edema"),
    "ane": ("ane", "anemia", "anaemia"),
    "grf": ("grf", "gfr", "egfr", "glomerular filtration rate"),
    "stage": ("stage", "ckd stage"),
    "affected": ("affected",),
    "age": ("age", "patient age"),
}

PANEL_SYNONYMS: dict[str, dict[str, tuple[str, ...]]] = {
    "heart_clinical": HEART_SYNONYMS,
    "liver_blood": LIVER_SYNONYMS,
    "kidney_clinical": KIDNEY_SYNONYMS,
}

EXCEL_BIN_FIXES = {
    1: "1-Jan",
    2: "2-Feb",
    3: "3-Mar",
}

SU_BIN_FIXES = {
    1: "2-Jan",
    2: "2-Feb",
    3: "4-Mar",
    4: "4-Apr",
}


def _normalize_key(raw: str) -> str:
    cleaned = raw.strip().lower()
    cleaned = re.sub(r"[^a-z0-9/() ]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _parse_bool_or_numeric(val: Any, positive_words: set[str], negative_words: set[str]) -> Any:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    text = str(val).strip().lower()
    if text in positive_words:
        return 1.0
    if text in negative_words:
        return 0.0
    num_match = re.search(r"[-+]?\d*\.?\d+", text)
    if num_match:
        return float(num_match.group(0))
    return np.nan


def _map_numeric_to_interval_category(col: str, val: Any, categories: list[str]) -> str | float:
    """Map raw string or numeric input onto the nearest trained interval bin in kidney_clinical."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan

    text = str(val).strip()
    if not text:
        return np.nan

    # Direct exact/case-insensitive match to known category
    lower_map = {c.lower().strip(): c for c in categories}
    if text.lower() in lower_map:
        return lower_map[text.lower()]

    if col == "stage":
        num_match = re.search(r"\d+", text)
        if num_match:
            candidate = f"s{num_match.group(0)}"
            if candidate in lower_map:
                return lower_map[candidate]
        return text

    # Parse numeric value from input
    num_match = re.search(r"[-+]?\d*\.?\d+", text)
    if not num_match:
        return text
    num = float(num_match.group(0))

    if col == "al":
        if num < 0:
            return "< 0" if "< 0" in categories else text
        if num >= 4:
            return "≥ 4" if "≥ 4" in categories else text
        rounded = int(round(num))
        if rounded == 0 and "< 0" in categories:
            return "< 0"
        return EXCEL_BIN_FIXES.get(rounded, text)

    if col == "su":
        if num < 0:
            return "< 0" if "< 0" in categories else text
        if num >= 4:
            return "≥ 4" if "≥ 4" in categories else text
        rounded = int(round(num))
        if rounded == 0 and "< 0" in categories:
            return "< 0"
        return SU_BIN_FIXES.get(rounded, text)

    if col == "age" and 12 <= num < 20 and "20-Dec" in categories:
        return "20-Dec"

    # Match interval bins: "< X", "≥ Y", "A - B"
    best_cat: str | None = None
    best_dist = float("inf")
    for cat in categories:
        c = cat.strip()
        if c.startswith("<"):
            bound_match = re.search(r"[-+]?\d*\.?\d+", c)
            if bound_match:
                hi = float(bound_match.group(0))
                if num < hi:
                    return cat
                dist = abs(num - hi)
                if dist < best_dist:
                    best_dist, best_cat = dist, cat
        elif c.startswith(("≥", ">=", ">")):
            bound_match = re.search(r"[-+]?\d*\.?\d+", c)
            if bound_match:
                lo = float(bound_match.group(0))
                if num >= lo:
                    return cat
                dist = abs(lo - num)
                if dist < best_dist:
                    best_dist, best_cat = dist, cat
        elif " - " in c:
            parts = c.split(" - ", 1)
            try:
                lo, hi = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if lo <= num <= hi:
                return cat
            mid = (lo + hi) / 2.0
            dist = abs(num - mid)
            if dist < best_dist:
                best_dist, best_cat = dist, cat

    return best_cat if best_cat is not None else text


def _normalize_feature_value(
    panel: str,
    col: str,
    raw_val: Any,
    model_info: dict[str, Any],
) -> Any:
    if raw_val is None:
        return np.nan

    if isinstance(raw_val, str) and not raw_val.strip():
        return np.nan

    if panel == "liver_blood" and col == "Gender":
        text = str(raw_val).strip().lower()
        if text in {"f", "female", "woman", "0"}:
            return "Female"
        if text in {"m", "male", "man", "1"}:
            return "Male"
        return str(raw_val).strip().title()

    if panel == "heart_clinical" and col == "sex":
        return _parse_bool_or_numeric(
            raw_val,
            positive_words={"m", "male", "man", "1", "true"},
            negative_words={"f", "female", "woman", "0", "false"},
        )

    if panel == "kidney_clinical" and col in model_info["cat_categories"]:
        return _map_numeric_to_interval_category(
            col, raw_val, model_info["cat_categories"][col]
        )

    pos_words = {"yes", "y", "true", "present", "abnormal", "poor", "high", "positive", "1"}
    neg_words = {"no", "n", "false", "absent", "normal", "good", "low", "negative", "0"}
    if col == "appet":
        # In CKD datasets, 0=good, 1=poor
        return _parse_bool_or_numeric(raw_val, {"poor", "bad", "1", "yes"}, {"good", "normal", "0", "no"})
    return _parse_bool_or_numeric(raw_val, pos_words, neg_words)


def _extract_structured_pairs(text: str) -> dict[str, Any]:
    """Tokenize JSON, CSV, or key:value / key=value pairs from clinical text."""
    stripped = text.strip()

    # 1. Try JSON object
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                return {_normalize_key(str(k)): v for k, v in data.items()}
        except ValueError:
            pass

    # 2. Try CSV header + single row
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 2 and "," in lines[0] and "," in lines[1]:
        headers = [h.strip() for h in lines[0].split(",")]
        values = [v.strip() for v in lines[1].split(",")]
        if len(headers) == len(values) and len(headers) >= 3:
            return {_normalize_key(h): v for h, v in zip(headers, values)}

    # 3. Extract key: value or key = value pairs across lines/commas/semicolons
    pairs: dict[str, Any] = {}
    segments = re.split(r"[\n;]+|,(?=\s*[A-Za-z_][A-Za-z0-9_ /()\-]{0,40}\s*[:=])", stripped)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        match = re.match(r"^([A-Za-z][A-Za-z0-9_ /()\-]{0,45}?)\s*[:=]\s*(.+)$", seg)
        if match:
            key = _normalize_key(match.group(1))
            val = match.group(2).strip()
            if key and val:
                pairs[key] = val

    return pairs


def _extract_natural_text_features(
    text: str,
    synonyms_map: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Fallback phrase-level tokenizer for unstructured clinical sentences."""
    lowered = text.lower()
    extracted: dict[str, Any] = {}

    # Detect standalone gender mentions
    if "sex" in synonyms_map or "Gender" in synonyms_map:
        target_key = "Gender" if "Gender" in synonyms_map else "sex"
        if re.search(r"\bfemale\b|\bwoman\b", lowered):
            extracted[target_key] = "Female"
        elif re.search(r"\bmale\b|\bman\b", lowered):
            extracted[target_key] = "Male"

    # Age patterns like "63 year old", "63yo", "age 63"
    age_key = "Age" if "Age" in synonyms_map else ("age" if "age" in synonyms_map else None)
    if age_key:
        age_match = re.search(r"\b(\d{1,3})\s*(?:year[s\s-]*old|yo|y/o|yrs?)\b", lowered)
        if age_match:
            extracted[age_key] = age_match.group(1)

    # Match "<synonym> [is/of/:|=] <value>"
    for col, aliases in synonyms_map.items():
        if col in extracted:
            continue
        for alias in sorted(aliases, key=len, reverse=True):
            escaped = re.escape(alias)
            # Numeric or interval or clinical word right after alias
            pattern = (
                rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
                r"(?:\s*\([^)]*\))?"
                r"\s*(?:is|of|was|:|=|\s)\s*"
                r"((?:[<≥>]=?\s*)?[-+]?\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?|yes|no|present|absent|normal|abnormal|good|poor|male|female|s[1-5])"
            )
            match = re.search(pattern, lowered)
            if match:
                extracted[col] = match.group(1).strip()
                break

    return extracted


def _map_text_to_panel_row(
    text: str,
    panel_name: str,
    model_info: dict[str, Any],
    structured_pairs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Build a feature dict for a given panel and count matched features."""
    feature_columns: list[str] = model_info["feature_columns"]
    synonyms_map = PANEL_SYNONYMS.get(panel_name, {})

    raw_matched: dict[str, Any] = {}

    # Check raw CSV row without header when panel is explicitly chosen
    stripped = text.strip()
    if "," in stripped and "\n" not in stripped and ":" not in stripped and "=" not in stripped:
        csv_parts = [p.strip() for p in stripped.split(",")]
        if len(csv_parts) == len(feature_columns):
            for col, val in zip(feature_columns, csv_parts):
                raw_matched[col] = val

    # Match structured key-value pairs using normalized column names & synonyms
    if not raw_matched and structured_pairs:
        for col in feature_columns:
            norm_col = _normalize_key(col)
            candidates = (norm_col,) + synonyms_map.get(col, ())
            for alias in candidates:
                norm_alias = _normalize_key(alias)
                if norm_alias in structured_pairs:
                    raw_matched[col] = structured_pairs[norm_alias]
                    break

    # Supplement with natural-language extraction for any remaining columns
    natural_hits = _extract_natural_text_features(text, synonyms_map)
    for col, val in natural_hits.items():
        if col in feature_columns and col not in raw_matched:
            raw_matched[col] = val

    row: dict[str, Any] = {}
    parsed_display: dict[str, Any] = {}
    matched_count = 0

    for col in feature_columns:
        if col in raw_matched:
            normalized = _normalize_feature_value(panel_name, col, raw_matched[col], model_info)
            is_missing = normalized is None or (
                isinstance(normalized, float) and np.isnan(normalized)
            )
            if not is_missing:
                row[col] = normalized
                parsed_display[col] = normalized
                matched_count += 1
                continue
        row[col] = np.nan

    return row, parsed_display, matched_count


# ---------------------------------------------------------------------------
# Singleton Registry & Public Inference API
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_registry(model_dir_str: str | None = None) -> ModelRegistry:
    model_dir = Path(model_dir_str) if model_dir_str else None
    return ModelRegistry(model_dir=model_dir)


def initialize_models(model_dir: Path | None = None) -> ModelRegistry:
    resolved = str((model_dir or (Path(__file__).parent / "model")).resolve())
    return get_registry(resolved)


def predict_image(
    image_stream,
    filename: str = "",
    model_dir: Path | None = None,
    top_k: int = 5,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Preprocess an MRI/X-Ray or medical image of any resolution/background and run inference."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise InvalidInputError(
                f"Unsupported file type '{ext}'. Please upload a PNG, JPG, JPEG, WEBP, BMP, or TIFF image."
            )

    registry = initialize_models(model_dir)
    if registry.image_model is None:
        raise ModelLoadError(
            registry.image_error or "Image screening model is unavailable."
        )

    try:
        with Image.open(image_stream) as raw_img:
            raw_img.load()
            orig_w, orig_h = raw_img.size
            if orig_w < 4 or orig_h < 4:
                raise InvalidInputError("Uploaded image is too small to analyze.")
            rgb, bg_color = _to_uint8_rgb(raw_img)
    except InvalidInputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidInputError(
            "The uploaded file could not be read as a valid image."
        ) from exc

    trimmed_rgb, was_trimmed = _trim_uniform_borders(rgb, bg_color)
    squared_img, was_padded = _pad_to_square(trimmed_rgb, bg_color)
    tensor = registry._image_transform(squared_img).unsqueeze(0)

    with torch.inference_mode():
        logits = registry.image_model(tensor)[0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()

    sorted_indices = np.argsort(probs)[::-1]
    k = max(1, min(top_k, len(probs)))

    clinical_entries: list[dict[str, Any]] = []
    for idx in sorted_indices:
        idx_int = int(idx)
        raw_label = registry.idx_to_class.get(idx_int, f"class_{idx_int}")
        domain_name, organ_name, condition_name, is_normal = _format_image_label(raw_label)
        raw_lower = raw_label.lower()
        is_non_clinical = (
            raw_lower in NON_CLINICAL_IMAGE_LABELS
            or raw_lower.endswith("__background")
            or condition_name.strip().lower() == "background"
        )
        if is_non_clinical:
            continue
        clinical_entries.append(
            {
                "label": condition_name,
                "organ": organ_name,
                "domain": domain_name,
                "raw_label": raw_label,
                "is_normal": is_normal,
                "prob_fraction": float(probs[idx_int]),
                "probability": round(float(probs[idx_int]) * 100.0, 2),
            }
        )
        if len(clinical_entries) >= k:
            break

    if not clinical_entries:
        organ_out = "Unidentified / General"
        condition_out = "Unclear / Needs Review"
        is_normal_out = False
        is_unclear = True
        status_out = "unclear"
        best = {
            "label": condition_out,
            "organ": organ_out,
            "domain": "Medical Screening",
            "raw_label": "unclear",
            "is_normal": False,
            "probability": 0.0,
        }
        top_probabilities = []
    else:
        best = clinical_entries[0]
        threshold = (
            IMAGE_CONFIDENCE_THRESHOLD
            if confidence_threshold is None
            else max(0.0, min(1.0, float(confidence_threshold)))
        )
        is_unclear = best["prob_fraction"] < threshold
        if is_unclear:
            organ_out = "Unidentified / General"
            condition_out = "Unclear / Needs Review"
            is_normal_out = False
            status_out = "unclear"
        else:
            organ_out = best["organ"]
            condition_out = best["label"]
            is_normal_out = best["is_normal"]
            status_out = "normal" if is_normal_out else "condition"
        top_probabilities = [
            {key: val for key, val in entry.items() if key != "prob_fraction"}
            for entry in clinical_entries
        ]

    return {
        "mode": "image",
        "filename": filename or "uploaded_image",
        "organ": organ_out,
        "condition": condition_out,
        "status": status_out,
        "is_normal": is_normal_out,
        "is_unclear": is_unclear,
        "domain": best["domain"],
        "raw_label": best["raw_label"],
        "confidence": best["probability"],
        "top_probabilities": top_probabilities,
        "preprocessing": {
            "original_size": [orig_w, orig_h],
            "trimmed_borders": was_trimmed,
            "aspect_padded": was_padded,
            "model_input_size": [IMAGE_INPUT_SIZE, IMAGE_INPUT_SIZE],
        },
        "notice": SCREENING_NOTICE,
    }


def predict_clinical_text(
    text: str,
    panel: str = "auto",
    model_dir: Path | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Parse clinical/lab text and run inference on the matching clinical tabular model."""
    if not isinstance(text, str) or not text.strip():
        raise InvalidInputError("Please enter or paste medical/clinical text before analyzing.")

    cleaned_text = text.strip()
    registry = initialize_models(model_dir)
    if not registry.tabular_models:
        detail = registry.tabular_manifest_error or "; ".join(
            f"{k}: {v}" for k, v in registry.tabular_errors.items()
        )
        raise ModelLoadError(
            f"Clinical tabular models could not be loaded. {detail}".strip()
        )

    panel_choice = (panel or "auto").strip().lower()
    if panel_choice != "auto":
        if panel_choice not in registry.tabular_models:
            err = registry.tabular_errors.get(panel_choice)
            if err:
                raise ModelLoadError(f"Selected panel '{panel_choice}' failed to load: {err}")
            raise InvalidInputError(
                f"Unknown clinical panel '{panel}'. Choose Auto-detect, Heart Clinical, Liver Blood, or Kidney Clinical."
            )
        candidate_panels = [panel_choice]
    else:
        candidate_panels = list(registry.tabular_models.keys())

    structured_pairs = _extract_structured_pairs(cleaned_text)
    lowered_text = cleaned_text.lower()

    best_candidate: tuple[float, int, str, dict[str, Any], dict[str, Any]] | None = None
    for p_name in candidate_panels:
        model_info = registry.tabular_models[p_name]
        row, parsed_display, matched_count = _map_text_to_panel_row(
            cleaned_text, p_name, model_info, structured_pairs
        )
        keyword_hits = sum(
            1 for kw in TABULAR_PANEL_INFO.get(p_name, {}).get("keywords", ()) if kw in lowered_text
        )
        coverage = matched_count / max(len(model_info["feature_columns"]), 1)
        score = matched_count * 2.0 + coverage * 3.0 + keyword_hits * 0.75
        if best_candidate is None or score > best_candidate[0]:
            best_candidate = (score, matched_count, p_name, row, parsed_display)

    assert best_candidate is not None
    _, matched_count, selected_panel, row, parsed_display = best_candidate
    model_info = registry.tabular_models[selected_panel]

    if matched_count < 2:
        raise InvalidInputError(
            "Could not extract enough structured clinical parameters from your text. "
            "Include at least 2 clinical measurements in 'key: value' or report format — for example:\n"
            "• Heart: age: 63, sex: 1, cp: 4, trestbps: 145, chol: 233, thalach: 150, oldpeak: 2.3\n"
            "• Liver: Age: 62, Gender: Male, TB: 7.3, DB: 4.1, Alkphos: 490, Sgpt: 60, Sgot: 68, ALB: 3.3\n"
            "• Kidney: age: 45, bp (Diastolic): 0, sg: 1.015, al: 2, bgr: 180, sc: 4.2, hemo: 9.5, htn: 1, dm: 1"
        )

    feature_columns = model_info["feature_columns"]
    df = pd.DataFrame([row], columns=feature_columns)

    try:
        probs = model_info["pipeline"].predict_proba(df)[0]
        pipeline_classes = list(model_info["pipeline"].classes_)
    except Exception as exc:
        raise ModelLoadError(
            f"Clinical model '{selected_panel}' failed during inference: {exc}"
        ) from exc

    prob_entries = []
    for cls_val, prob in zip(pipeline_classes, probs):
        cls_idx = int(cls_val) if str(cls_val).isdigit() else cls_val
        raw_class = model_info["class_map"].get(cls_idx, str(cls_val))
        organ_name, display_label, is_normal = _format_tabular_label(selected_panel, raw_class)
        prob_entries.append(
            {
                "label": display_label,
                "organ": organ_name,
                "domain": model_info["title"],
                "raw_label": raw_class,
                "is_normal": is_normal,
                "probability": round(float(prob) * 100.0, 2),
            }
        )

    prob_entries.sort(key=lambda item: item["probability"], reverse=True)
    best = prob_entries[0]

    threshold = (
        TEXT_CONFIDENCE_THRESHOLD
        if confidence_threshold is None
        else max(0.0, min(1.0, float(confidence_threshold)))
    )
    is_unclear = (best["probability"] / 100.0) < threshold
    if is_unclear:
        condition_out = "Unclear / Needs Review"
        is_normal_out = False
        status_out = "unclear"
    else:
        condition_out = best["label"]
        is_normal_out = best["is_normal"]
        status_out = "normal" if is_normal_out else "condition"

    return {
        "mode": "text",
        "panel": selected_panel,
        "organ": best["organ"],
        "condition": condition_out,
        "status": status_out,
        "is_normal": is_normal_out,
        "is_unclear": is_unclear,
        "domain": model_info["title"],
        "raw_label": best["raw_label"],
        "confidence": best["probability"],
        "top_probabilities": prob_entries,
        "matched_features": matched_count,
        "total_features": len(feature_columns),
        "parsed_values": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in parsed_display.items()},
        "notice": SCREENING_NOTICE,
    }


def format_prediction_for_chat(prediction: dict[str, Any]) -> str:
    """Render minimal prediction output (body part / organ and finding) for chat history."""
    organ = prediction.get("organ") or prediction.get("domain", "Medical Screening")
    condition = prediction.get("condition", "Unknown")
    return f"Body Part / Organ: {organ}\nResult: {condition}"
