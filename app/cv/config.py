"""Runtime configuration for CV, OCR, YOLO, and VLM components."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().casefold() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


DEFAULT_LOCAL_WEIGHTS = ROOT / "models" / "pcb-yolov8s-detection.pt"


def _default_weights() -> str:
    if DEFAULT_LOCAL_WEIGHTS.is_file():
        return "models/pcb-yolov8s-detection.pt"
    return "yolov8s-worldv2.pt"


@dataclass(frozen=True)
class CvConfig:
    vlm_api_key: str = ""
    vlm_base_url: str = "https://api.openai.com/v1"
    vlm_model: str = "gpt-4o-mini"
    vlm_timeout_seconds: float = 11.0
    vlm_max_image_side: int = 1400
    yolo_weights: str = "models/pcb-yolov8s-detection.pt"
    yolo_enabled: bool = True
    yolo_confidence: float = 0.22
    yolo_auto_download: bool = False
    clarify_confidence: float = 0.75
    ocr_enabled: bool = True

    @property
    def has_vlm(self) -> bool:
        return bool(self.vlm_api_key.strip())


def load_config(env_file: Path | None = None) -> CvConfig:
    if load_dotenv is not None:
        candidate = env_file or (ROOT / ".env")
        if candidate.is_file():
            load_dotenv(candidate, override=False)

    api_key = (
        os.environ.get("VLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or ""
    ).strip()
    base_url = (os.environ.get("VLM_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    model = (os.environ.get("VLM_MODEL") or "gpt-4o-mini").strip()

    return CvConfig(
        vlm_api_key=api_key,
        vlm_base_url=base_url,
        vlm_model=model,
        vlm_timeout_seconds=max(1.0, min(14.0, _env_float("VLM_TIMEOUT_SECONDS", 11.0))),
        vlm_max_image_side=max(512, _env_int("VLM_MAX_IMAGE_SIDE", 1400)),
        yolo_weights=(os.environ.get("YOLO_WEIGHTS") or _default_weights()).strip(),
        yolo_enabled=_env_bool("YOLO_ENABLED", True),
        yolo_confidence=max(0.05, min(0.95, _env_float("YOLO_CONFIDENCE", 0.22))),
        yolo_auto_download=_env_bool("YOLO_AUTO_DOWNLOAD", False),
        clarify_confidence=max(0.1, min(0.99, _env_float("CV_CLARIFY_CONFIDENCE", 0.75))),
        ocr_enabled=_env_bool("OCR_ENABLED", True),
    )
