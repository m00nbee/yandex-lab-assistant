"""YOLO component detector with OpenCV candidate proposal fusion and NMS."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .board import BoardAnalysis
from .config import ROOT, CvConfig, load_config

if TYPE_CHECKING:
    from .connections import ConnectionAnalysis

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "logs/ultralytics"))

_MODEL_LOCK = Lock()
_MODEL_CACHE: dict[str, object] = {}

YOLO_WORLD_CLASSES = [
    "resistor",
    "led",
    "electrolytic capacitor",
    "transistor",
    "diode",
    "integrated circuit chip",
    "jumper wire",
    "battery",
    "breadboard",
]

_LABEL_TO_TYPE = {
    "resistor": "resistor",
    "led": "led",
    "light emitting diode": "led",
    "electrolytic capacitor": "electrolytic_capacitor",
    "capacitor": "capacitor",
    "transistor": "transistor",
    "diode": "diode",
    "integrated circuit chip": "ic",
    "ic": "ic",
    "microcontroller": "ic",
    "jumper wire": "wire",
    "wire": "wire",
    "battery": "dc_source",
    "power supply": "dc_source",
    "breadboard": "breadboard",
    "button": "button",
    "switch": "switch",
    "switch/button": "switch",
    "potentiometer": "potentiometer",
    "buzzer": "buzzer",
    "connector": "connector",
    "marker": "connector",
    "relay": "relay",
    "inductor": "inductor",
    "fuse": "fuse",
    "transformer": "transformer",
    "display": "display",
    "clock": "clock",
    "oscillator": "clock",
}

_PREFIX_BY_TYPE = {
    "resistor": "R",
    "led": "D",
    "diode": "D",
    "electrolytic_capacitor": "C",
    "capacitor": "C",
    "transistor": "Q",
    "ic": "U",
    "wire": "W",
    "dc_source": "V",
    "button": "S",
    "switch": "S",
    "potentiometer": "RV",
    "buzzer": "BZ",
    "connector": "J",
    "relay": "K",
    "inductor": "L",
    "fuse": "F",
    "transformer": "T",
    "display": "DS",
    "clock": "Y",
}


@dataclass(frozen=True)
class Detection:
    id: str
    type: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    source: str  # "yolo" | "opencv"


def _resolve_weights(weights: str) -> Path | None:
    candidate = Path(weights)
    if candidate.is_file():
        return candidate
    in_root = ROOT / weights
    if in_root.is_file():
        return in_root
    in_models = ROOT / "models" / weights
    if in_models.is_file():
        return in_models
    return None


def get_detector_metadata(config: CvConfig | None = None) -> dict[str, Any]:
    """Inspect active YOLO weights and report backend/model family (e.g. yolov8 vs yolo26)."""
    cfg = config or load_config()
    weights_name = Path(cfg.yolo_weights).name.casefold()
    resolved = _resolve_weights(cfg.yolo_weights)
    if "yolo26" in weights_name:
        family = "yolo26"
    elif "world" in weights_name:
        family = "yolo-world"
    elif "yolov8" in weights_name:
        family = "yolov8"
    else:
        family = "yolo"
    return {
        "yolo_enabled": cfg.yolo_enabled,
        "weights": cfg.yolo_weights,
        "weights_resolved": str(resolved) if resolved else None,
        "model_family": family,
        "confidence_threshold": cfg.yolo_confidence,
        "imgsz": 640,
    }


def _get_yolo_model(config: CvConfig):
    if not config.yolo_enabled:
        return None
    local_path = _resolve_weights(config.yolo_weights)
    if local_path is None and not config.yolo_auto_download:
        return None

    key = str(local_path or config.yolo_weights)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            from ultralytics import YOLO, YOLOWorld

            is_world = "world" in Path(key).name.casefold()
            model = YOLOWorld(key) if is_world else YOLO(key)
            if is_world and hasattr(model, "set_classes"):
                current_names = list((getattr(model, "names", {}) or {}).values())
                if current_names != YOLO_WORLD_CLASSES:
                    try:
                        model.set_classes(YOLO_WORLD_CLASSES)
                    except Exception:
                        return None
            _MODEL_CACHE[key] = model
            return model
        except Exception:
            return None


def _iou_and_containment(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> tuple[float, float]:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0, 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    iou = inter / float(area_a + area_b - inter)
    containment = inter / float(min(area_a, area_b))
    return iou, containment


def _run_yolo(
    image_bgr: np.ndarray,
    board: BoardAnalysis,
    config: CvConfig,
) -> list[tuple[str, tuple[int, int, int, int], float, str]]:
    model = _get_yolo_model(config)
    if model is None:
        return []
    h, w = image_bgr.shape[:2]
    min_dim = min(h, w)
    results = model.predict(
        source=image_bgr,
        conf=config.yolo_confidence,
        imgsz=640,
        verbose=False,
    )
    out: list[tuple[str, tuple[int, int, int, int], float, str]] = []
    for res in results:
        names = res.names or {}
        if res.boxes is None:
            continue
        for box in res.boxes:
            cls_idx = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_name = str(names.get(cls_idx, "")).strip().casefold()
            ctype = _LABEL_TO_TYPE.get(raw_name)
            if ctype is None or ctype == "breadboard":
                continue
            coords = [int(round(v)) for v in box.xyxy[0].tolist()]
            x1, y1, x2, y2 = coords
            bw, bh = max(0, x2 - x1), max(0, y2 - y1)
            # Suppress tiny low-confidence false positives on breadboard pin holes.
            if board.board_type == "breadboard" and ctype in {"ic", "connector"}:
                if max(bw, bh) < max(26, int(min_dim * 0.045)) and conf < 0.72:
                    continue
            out.append((ctype, (x1, y1, x2, y2), conf, "yolo"))
    return out


def _propose_opencv_components(
    image_bgr: np.ndarray,
    board: BoardAnalysis,
) -> list[tuple[str, tuple[int, int, int, int], float, str]]:
    """Lightweight OpenCV region proposals for resistors, LEDs, and electrolytic capacitors."""
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    proposals: list[tuple[str, tuple[int, int, int, int], float, str]] = []

    rail_suppress = np.zeros((h, w), dtype=np.uint8)
    for rail in board.rails:
        rx1, ry1, rx2, ry2 = rail.bbox
        cv2.rectangle(rail_suppress, (max(0, rx1 - 4), max(0, ry1 - 4)), (min(w, rx2 + 4), min(h, ry2 + 4)), 255, -1)

    min_dim = min(h, w)
    img_area = float(h * w)
    min_area = max(120, int(img_area * 0.0005))
    max_area = int(img_area * 0.06)

    # 1. Beige / tan or sky-blue axial resistor bodies
    beige = cv2.inRange(hsv, np.array([10, 45, 95]), np.array([28, 165, 240]))
    blue_body = cv2.inRange(hsv, np.array([88, 60, 95]), np.array([112, 210, 245]))
    res_mask = cv2.bitwise_or(beige, blue_body)
    res_mask[rail_suppress > 0] = 0
    k_res = max(9, (min_dim // 45) | 1)
    res_mask = cv2.morphologyEx(res_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_res, k_res)))
    contours, _ = cv2.findContours(res_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    resistor_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Skip background regions touching the outer edge when overly large.
        touches_edge = bx <= 3 or by <= 3 or (bx + bw) >= (w - 3) or (by + bh) >= (h - 3)
        if touches_edge and (bw * bh) > img_area * 0.015:
            continue
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        if 1.6 <= aspect <= 6.5 and max(bw, bh) >= max(24, min_dim // 25):
            # Reject uniform flat surfaces (walls, fingers, white plastic) lacking band contrast.
            roi_lab = cv2.cvtColor(image_bgr[by : by + bh, bx : bx + bw], cv2.COLOR_BGR2LAB)
            axis_prof = np.median(roi_lab, axis=0 if bw >= bh else 1)
            if float(np.std(axis_prof)) < 8.5:
                continue
            pad_x, pad_y = max(4, bw // 8), max(4, bh // 6)
            box = (max(0, bx - pad_x), max(0, by - pad_y), min(w, bx + bw + pad_x), min(h, by + bh + pad_y))
            resistor_boxes.append(box)
            proposals.append(("resistor", box, 0.62, "opencv"))

    # 2. Compact saturated LED domes (red, green, yellow, blue)
    led_red1 = cv2.inRange(hsv, np.array([0, 135, 95]), np.array([8, 255, 255]))
    led_red2 = cv2.inRange(hsv, np.array([169, 135, 95]), np.array([180, 255, 255]))
    led_green = cv2.inRange(hsv, np.array([42, 125, 95]), np.array([82, 255, 255]))
    led_yellow = cv2.inRange(hsv, np.array([22, 135, 120]), np.array([35, 255, 255]))
    led_mask = cv2.bitwise_or(cv2.bitwise_or(led_red1, led_red2), cv2.bitwise_or(led_green, led_yellow))
    led_mask[rail_suppress > 0] = 0
    led_mask = cv2.morphologyEx(led_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(led_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area * 0.4):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        fill = area / float(max(1, bw * bh))
        if aspect <= 1.75 and fill >= 0.48:
            led_box = (max(0, bx - 6), max(0, by - 4), min(w, bx + bw + 6), min(h, by + bh + max(18, bh)))
            # Do not mistake a resistor's colored band for an LED.
            if any(_iou_and_containment((bx, by, bx + bw, by + bh), rbox)[1] > 0.55 for rbox in resistor_boxes):
                continue
            proposals.append(("led", led_box, 0.60, "opencv"))

    # 3. Dark cylindrical or rectangular packages (electrolytic capacitors / TO-92 / ICs)
    dark = cv2.inRange(hsv, np.array([0, 0, 10]), np.array([180, 145, 78]))
    dark[rail_suppress > 0] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # Use RETR_LIST so components on a bright breadboard inside a dark table background are still detected.
    contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area * 1.5 <= area <= max_area):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        touches_edge = bx <= 3 or by <= 3 or (bx + bw) >= (w - 3) or (by + bh) >= (h - 3)
        if touches_edge and (bw * bh) > img_area * 0.02:
            continue
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        fill = area / float(max(1, bw * bh))
        if aspect <= 2.4 and fill >= 0.52:
            # Check slightly expanded ROI so a pale '-' stripe on the cylinder edge is included in the bbox.
            ex1, ey1 = max(0, bx - max(8, bw // 4)), max(0, by - 4)
            ex2, ey2 = min(w, bx + bw + max(8, bw // 4)), min(h, by + bh + 4)
            roi_hsv = hsv[ey1:ey2, ex1:ex2]
            pale_mask = cv2.inRange(roi_hsv, np.array([0, 0, 155]), np.array([180, 65, 255]))
            # Restrict pale check to stripe-like brightness inside the cylinder height, excluding bright white breadboard.
            body_hsv = hsv[by : by + bh, max(0, bx - 12) : min(w, bx + bw + 12)]
            pale_band = cv2.inRange(body_hsv, np.array([0, 0, 155]), np.array([180, 65, 255]))
            pale_cols = np.where(np.mean(pale_band > 0, axis=0) > 0.45)[0]
            if pale_cols.size >= 3 and pale_cols.size < max(6, body_hsv.shape[1] * 0.45):
                cbx1 = min(bx, max(0, bx - 12) + int(pale_cols[0]))
                cbx2 = max(bx + bw, max(0, bx - 12) + int(pale_cols[-1]) + 1)
                proposals.append(("electrolytic_capacitor", (cbx1, by, cbx2, by + bh), 0.58, "opencv"))
            else:
                pale_ratio = cv2.countNonZero(
                    cv2.inRange(hsv[by : by + bh, bx : bx + bw], np.array([0, 0, 155]), np.array([180, 65, 255]))
                ) / float(max(1, bw * bh))
                ctype = "electrolytic_capacitor" if pale_ratio >= 0.08 else "transistor"
                proposals.append((ctype, (bx, by, bx + bw, by + bh), 0.55, "opencv"))

    return proposals


def detect_components(
    image_bgr: np.ndarray,
    board: BoardAnalysis,
    config: CvConfig | None = None,
    *,
    connections: ConnectionAnalysis | None = None,
) -> list[Detection]:
    """Stage 3: Detect electronic components separately (YOLO + OpenCV + NMS) using Stage 1/2 context."""
    cfg = config or load_config()
    raw: list[tuple[str, tuple[int, int, int, int], float, str]] = []
    raw.extend(_run_yolo(image_bgr, board, cfg))
    raw.extend(_propose_opencv_components(image_bgr, board))

    wire_boxes = [w.bbox for w in (connections.wires if connections is not None else [])]

    # Sort YOLO before OpenCV proposals, then by confidence descending.
    raw.sort(key=lambda item: (item[3] == "yolo", item[2]), reverse=True)

    all_resistors = [c[1] for c in raw if c[0] == "resistor"]
    kept: list[tuple[str, tuple[int, int, int, int], float, str]] = []
    for cand in raw:
        ctype, bbox, _, src = cand
        if connections is not None and ctype == "wire":
            continue
        if src == "opencv" and wire_boxes:
            if any(
                (lambda iou, cont: iou >= 0.55 or cont >= 0.72)(*_iou_and_containment(bbox, wbox))
                for wbox in wire_boxes
            ):
                continue
        if src == "opencv" and ctype in {"led", "transistor", "electrolytic_capacitor"}:
            if any(_iou_and_containment(bbox, rbox)[1] > 0.50 for rbox in all_resistors):
                continue
        suppressed = False
        for prev_type, prev_bbox, _, _ in kept:
            iou, containment = _iou_and_containment(bbox, prev_bbox)
            if iou > 0.45 or (ctype == prev_type and containment > 0.65):
                suppressed = True
                break
        if suppressed:
            continue
        kept.append(cand)

    # Sort top-to-bottom, left-to-right for deterministic component IDs.
    kept.sort(key=lambda item: (item[1][1] // 25, item[1][0]))

    counters: dict[str, int] = {}
    detections: list[Detection] = []
    for ctype, bbox, conf, src in kept:
        prefix = _PREFIX_BY_TYPE.get(ctype, "X")
        counters[prefix] = counters.get(prefix, 0) + 1
        detections.append(Detection(
            id=f"{prefix}{counters[prefix]}",
            type=ctype,
            bbox=bbox,
            confidence=conf,
            source=src,
        ))
    return detections
