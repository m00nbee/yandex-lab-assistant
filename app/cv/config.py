"""Runtime configuration for CV, OCR, YOLO, and VLM components."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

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
    yandex_folder_id: str = ""
    vlm_max_completion_tokens: int = 4096

    @property
    def has_vlm(self) -> bool:
        return bool(self.vlm_api_key.strip())

    @property
    def vlm_provider(self) -> str:
        host = urlsplit(self.vlm_base_url).hostname
        if host == "ai.api.cloud.yandex.net":
            return "yandex"
        return "openai" if host == "api.openai.com" else "openai_compatible"


def load_config(env_file: Path | None = None) -> CvConfig:
    if load_dotenv is not None:
        candidate = env_file or (ROOT / ".env")
        if candidate.is_file():
            load_dotenv(candidate, override=False)

    base_url = (os.environ.get("VLM_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    is_yandex = CvConfig(vlm_base_url=base_url).vlm_provider == "yandex"
    fallback_key = os.environ.get("YANDEX_API_KEY") if is_yandex else (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
    )
    api_key = (os.environ.get("VLM_API_KEY", "").strip() or fallback_key or "").strip()
    default_model = "qwen3.6-35b-a3b" if is_yandex else "gpt-4o-mini"
    model = os.environ.get("VLM_MODEL", "").strip() or default_model

    return CvConfig(
        vlm_api_key=api_key,
        vlm_base_url=base_url,
        vlm_model=model,
        yandex_folder_id=os.environ.get("YANDEX_FOLDER_ID", "").strip(),
        vlm_max_completion_tokens=max(1, _env_int("VLM_MAX_COMPLETION_TOKENS", 4096)),
        vlm_timeout_seconds=max(1.0, min(14.0, _env_float("VLM_TIMEOUT_SECONDS", 11.0))),
        vlm_max_image_side=max(512, _env_int("VLM_MAX_IMAGE_SIDE", 1400)),
        yolo_weights=(os.environ.get("YOLO_WEIGHTS") or _default_weights()).strip(),
        yolo_enabled=_env_bool("YOLO_ENABLED", True),
        yolo_confidence=max(0.05, min(0.95, _env_float("YOLO_CONFIDENCE", 0.22))),
        yolo_auto_download=_env_bool("YOLO_AUTO_DOWNLOAD", False),
        clarify_confidence=max(0.1, min(0.99, _env_float("CV_CLARIFY_CONFIDENCE", 0.75))),
        ocr_enabled=_env_bool("OCR_ENABLED", True),
    )
