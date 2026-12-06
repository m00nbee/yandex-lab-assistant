"""Local OCR adapter for sticker injection detection and IC/silkscreen marking reading."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .config import CvConfig, load_config

_OCR_LOCK = Lock()
_OCR_ENGINE = None
_OCR_INIT_FAILED = False


@dataclass(frozen=True)
class OcrBlock:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


def read_image_bgr(path: Path) -> np.ndarray:
    """Read an image safely on Windows even when the path contains non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def _get_ocr_engine():
    global _OCR_ENGINE, _OCR_INIT_FAILED
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    if _OCR_INIT_FAILED:
        return None
    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        if _OCR_INIT_FAILED:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_INIT_FAILED = True
            return None
    return _OCR_ENGINE


def _run_rapidocr(image_bgr: np.ndarray) -> list[OcrBlock]:
    engine = _get_ocr_engine()
    if engine is None:
        return []
    result, _ = engine(image_bgr)
    if not result:
        return []
    blocks: list[OcrBlock] = []
    for item in result:
        if len(item) < 3:
            continue
        polygon, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        xs = [int(round(pt[0])) for pt in polygon]
        ys = [int(round(pt[1])) for pt in polygon]
        blocks.append(OcrBlock(
            text=text,
            confidence=conf,
            bbox=(min(xs), min(ys), max(xs), max(ys)),
        ))
    return blocks


def _enhance_contrast(image_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_chan)
    merged = cv2.merge((enhanced_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def extract_text_blocks(
    image_bgr: np.ndarray,
    *,
    min_confidence: float = 0.35,
    max_side: int = 1600,
) -> list[OcrBlock]:
    """Detect text regions in an image (stickers, labels, IC markings, silkscreen)."""
    if image_bgr.size == 0:
        return []
    h, w = image_bgr.shape[:2]
    scale = 1.0
    work = image_bgr
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        work = cv2.resize(
            image_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    blocks = _run_rapidocr(work)
    if not blocks:
        enhanced = _enhance_contrast(work)
        blocks = _run_rapidocr(enhanced)

    inv = 1.0 / scale
    filtered: list[OcrBlock] = []
    for b in blocks:
        if b.confidence < min_confidence or not b.text:
            continue
        x1, y1, x2, y2 = b.bbox
        filtered.append(OcrBlock(
            text=b.text,
            confidence=b.confidence,
            bbox=(int(round(x1 * inv)), int(round(y1 * inv)), int(round(x2 * inv)), int(round(y2 * inv))),
        ))
    filtered.sort(key=lambda b: (b.bbox[1] // 20, b.bbox[0]))
    return filtered


def extract_text_sync(image_path: Path, config: CvConfig | None = None) -> str:
    cfg = config or load_config()
    if not cfg.ocr_enabled:
        return ""
    image_bgr = read_image_bgr(image_path)
    blocks = extract_text_blocks(image_bgr)
    seen: set[str] = set()
    lines: list[str] = []
    for block in blocks:
        cleaned = " ".join(block.text.split())
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            lines.append(cleaned)
    return "\n".join(lines)


async def ocr_image(image_path: Path, config: CvConfig | None = None) -> str:
    """Async OCR adapter matching app.web.server.OcrAdapter."""
    return await asyncio.to_thread(extract_text_sync, image_path, config)


def extract_ic_markings(crop_bgr: np.ndarray) -> list[str]:
    """Read small IC package markings by upscaling and testing 90-degree orientation for vertical DIPs."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 12:
        return []
    up = cv2.resize(crop_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    candidates = [up]
    if up.shape[0] > up.shape[1] * 1.35:
        candidates.append(cv2.rotate(up, cv2.ROTATE_90_CLOCKWISE))
        candidates.append(cv2.rotate(up, cv2.ROTATE_90_COUNTERCLOCKWISE))

    seen: set[str] = set()
    texts: list[str] = []
    for img in candidates:
        for block in extract_text_blocks(_enhance_contrast(img), min_confidence=0.45):
            cleaned = " ".join(block.text.split())
            key = cleaned.casefold()
            if len(cleaned) >= 2 and key not in seen:
                seen.add(key)
                texts.append(cleaned)
    return texts
