"""Deterministic OpenCV analyzers for resistors, polarity, TO-92 orientation, and wire occlusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from .board import BoardAnalysis
from .ocr import OcrBlock

# Standard IEC 60062 color band digits and multipliers
_BAND_DIGITS: dict[str, int] = {
    "black": 0,
    "brown": 1,
    "red": 2,
    "orange": 3,
    "yellow": 4,
    "green": 5,
    "blue": 6,
    "violet": 7,
    "grey": 8,
    "white": 9,
}

_BAND_MULTIPLIERS: dict[str, float] = {
    "black": 1.0,
    "brown": 10.0,
    "red": 100.0,
    "orange": 1_000.0,
    "yellow": 10_000.0,
    "green": 100_000.0,
    "blue": 1_000_000.0,
    "violet": 10_000_000.0,
    "gold": 0.1,
    "silver": 0.01,
}

_TOLERANCE_ONLY = {"gold", "silver"}


@dataclass(frozen=True)
class ResistorAnalysis:
    resistance_ohm: float | None
    bands: list[str]
    confidence: float
    sharpness: float
    issue: str | None = None  # e.g. "blurry", "bands_unreadable"


@dataclass(frozen=True)
class PolarityAnalysis:
    known: bool
    positive_hint: Literal["left", "right", "top", "bottom", "unknown"]
    confidence: float
    method: str
    issue: str | None = None


@dataclass(frozen=True)
class WireSegment:
    color: str
    start: tuple[int, int]
    end: tuple[int, int]
    start_node: str | None
    end_node: str | None
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class OcclusionEvent:
    component_id: str
    wire_color: str
    overlap_bbox: tuple[int, int, int, int]
    reason: str


def assess_sharpness(crop_bgr: np.ndarray) -> tuple[float, float]:
    """Return (raw_laplacian_variance, normalized_confidence in [0, 1])."""
    if crop_bgr.size == 0:
        return 0.0, 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    # Normalize size so blur metric stays comparable across resolutions.
    resized = cv2.resize(gray, (128, 64), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(resized, cv2.CV_64F).var())
    # Empirical scale: heavily blurred crops sit < 45; crisp components sit > 120.
    conf = max(0.0, min(1.0, (lap_var - 15.0) / 140.0))
    return lap_var, conf


def _rotate_horizontal(crop_bgr: np.ndarray) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    if h <= 4 or w <= 4:
        return crop_bgr
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    pts = cv2.findNonZero(edges)
    if pts is None or len(pts) < 10:
        return cv2.rotate(crop_bgr, cv2.ROTATE_90_CLOCKWISE) if h > w else crop_bgr
    rect = cv2.minAreaRect(pts)
    (_, _), (rw, rh), angle = rect
    if rw < rh:
        angle += 90.0
    if abs(angle) < 4.0:
        return crop_bgr
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(crop_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if rotated.shape[0] > rotated.shape[1]:
        rotated = cv2.rotate(rotated, cv2.ROTATE_90_CLOCKWISE)
    return rotated


def _classify_band_color(bgr: np.ndarray) -> tuple[str, float]:
    pixel = np.uint8([[np.clip(bgr, 0, 255)]])
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    l_val, a_val, b_val = int(lab[0]), int(lab[1]), int(lab[2])

    # Neutral colors first: black, grey, white, silver
    if v < 62 and s < 95:
        return "black", 0.90
    if s < 38:
        if v > 195:
            return "white", 0.85
        if v > 145:
            return "silver", 0.72
        return "grey", 0.78

    # Chromatic hues (OpenCV H in 0..179)
    if h <= 8 or h >= 166:
        if v < 135 and a_val < 165:
            return "brown", 0.84
        return "red", 0.88
    if 9 <= h <= 24:
        if v < 145 and (s < 165 or l_val < 115):
            return "brown", 0.86
        if h >= 16 and (s < 205 or v < 215):
            return "gold", 0.82
        if h <= 20:
            return "orange", 0.85
    if 21 <= h <= 37:
        if v < 165 and s < 150:
            return "gold", 0.80
        return "yellow", 0.88
    if 38 <= h <= 86:
        return "green", 0.86
    if 87 <= h <= 132:
        return "blue", 0.86
    if 133 <= h <= 165:
        return "violet", 0.82
    return "brown", 0.60


def _decode_bands(bands: list[str], gaps: list[int]) -> tuple[float | None, float]:
    if len(bands) < 3 or len(bands) > 5:
        return None, 0.3

    seq = list(bands)
    # Orient so tolerance band (gold/silver) sits at the end.
    if seq[0] in _TOLERANCE_ONLY and seq[-1] not in _TOLERANCE_ONLY:
        seq.reverse()
    elif len(gaps) >= 2 and gaps[0] > gaps[-1] * 1.45 and seq[-1] not in _TOLERANCE_ONLY:
        seq.reverse()

    if len(seq) >= 4 and seq[-1] in {"gold", "silver", "brown", "red", "green", "blue", "violet", "grey"}:
        core = seq[:-1]
    else:
        core = seq[:3]

    # Reject impossible IEC 60062 sequences (gold/silver cannot be digit bands, white on glare is unreliable).
    if any(d in _TOLERANCE_ONLY for d in core[:-1]):
        return None, 0.30
    if core.count("white") >= 2:
        return None, 0.30

    if len(core) == 3:
        d1, d2, mult_name = core
        if d1 not in _BAND_DIGITS or d2 not in _BAND_DIGITS or mult_name not in _BAND_MULTIPLIERS:
            return None, 0.35
        ohms = (_BAND_DIGITS[d1] * 10 + _BAND_DIGITS[d2]) * _BAND_MULTIPLIERS[mult_name]
        if not (1.0 <= ohms <= 10_000_000.0):
            return None, 0.35
        return round(ohms, 3), 0.86
    if len(core) == 4:
        d1, d2, d3, mult_name = core
        if (
            d1 not in _BAND_DIGITS
            or d2 not in _BAND_DIGITS
            or d3 not in _BAND_DIGITS
            or mult_name not in _BAND_MULTIPLIERS
        ):
            return None, 0.35
        ohms = (
            _BAND_DIGITS[d1] * 100 + _BAND_DIGITS[d2] * 10 + _BAND_DIGITS[d3]
        ) * _BAND_MULTIPLIERS[mult_name]
        if not (1.0 <= ohms <= 10_000_000.0):
            return None, 0.35
        return round(ohms, 3), 0.86
    return None, 0.35


def analyze_resistor(crop_bgr: np.ndarray, *, min_sharpness_conf: float = 0.50) -> ResistorAnalysis:
    """Decode 4/5-band resistor value using OpenCV color profile along the body axis."""
    lap_var, sharp_conf = assess_sharpness(crop_bgr)
    if sharp_conf < min_sharpness_conf:
        return ResistorAnalysis(
            resistance_ohm=None,
            bands=[],
            confidence=min(0.68, sharp_conf),
            sharpness=lap_var,
            issue="blurry",
        )

    aligned = _rotate_horizontal(crop_bgr)
    h, w = aligned.shape[:2]
    y0, y1 = max(0, int(h * 0.28)), min(h, int(h * 0.72))
    x0, x1 = max(0, int(w * 0.10)), min(w, int(w * 0.90))
    strip = aligned[y0:y1, x0:x1]
    if strip.shape[0] < 3 or strip.shape[1] < 16:
        return ResistorAnalysis(None, [], 0.35, lap_var, issue="crop_too_small")

    # Trim outer background/lead margins so breadboard plastic doesn't masquerade as white bands.
    strip_hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    col_s = np.median(strip_hsv[:, :, 1], axis=0)
    col_v = np.median(strip_hsv[:, :, 2], axis=0)
    body_cols = np.where((col_s >= 35) | (col_v <= 175))[0]
    if body_cols.size >= 16:
        bx0 = int(body_cols[0])
        bx1 = int(body_cols[-1]) + 1
        margin = max(2, int((bx1 - bx0) * 0.03))
        if (bx1 - bx0) - 2 * margin >= 14:
            strip = strip[:, bx0 + margin : bx1 - margin]

    # Median over vertical cross-section suppresses reflections on the cylindrical body.
    col_bgr = np.median(strip, axis=0).astype(np.uint8)  # shape (W, 3)
    col_bgr_img = col_bgr.reshape(1, -1, 3)
    col_lab = cv2.cvtColor(col_bgr_img, cv2.COLOR_BGR2LAB)[0].astype(np.float32)

    bg_lab = np.median(col_lab, axis=0)
    dist = np.linalg.norm(col_lab - bg_lab, axis=1)
    # Include lightness drop for black/dark bands on medium bodies.
    l_diff = np.abs(col_lab[:, 0] - bg_lab[0])
    score = np.maximum(dist, l_diff * 1.15)
    score = cv2.GaussianBlur(score.reshape(1, -1), (3, 1), 0).ravel()

    bg_noise = float(np.percentile(score, 40))
    thresh = max(12.5, bg_noise + 8.5)
    active = score >= thresh

    w_strip = len(active)
    min_bw = max(2, int(w_strip * 0.02))
    max_bw = max(8, int(w_strip * 0.26))
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(active):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if min_bw <= (idx - start) <= max_bw:
                segments.append((start, idx))
            start = None
    if start is not None and min_bw <= (w_strip - start) <= max_bw:
        segments.append((start, w_strip))

    if not (3 <= len(segments) <= 5):
        return ResistorAnalysis(None, [], 0.45, lap_var, issue="bands_unreadable")

    bands: list[str] = []
    band_confs: list[float] = []
    centers: list[int] = []
    for s_idx, e_idx in segments:
        pad = max(0, (e_idx - s_idx) // 5)
        inner = col_bgr[s_idx + pad : max(s_idx + pad + 1, e_idx - pad)]
        median_bgr = np.median(inner, axis=0)
        color_name, c_conf = _classify_band_color(median_bgr)
        bands.append(color_name)
        band_confs.append(c_conf)
        centers.append((s_idx + e_idx) // 2)

    gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    ohms, decode_conf = _decode_bands(bands, gaps)
    if ohms is None:
        return ResistorAnalysis(None, bands, 0.50, lap_var, issue="bands_unreadable")

    total_conf = min(0.95, min(band_confs) * 0.45 + decode_conf * 0.35 + sharp_conf * 0.20)
    return ResistorAnalysis(
        resistance_ohm=ohms,
        bands=bands,
        confidence=total_conf,
        sharpness=lap_var,
        issue=None if total_conf >= 0.75 else "low_confidence",
    )


def analyze_capacitor_polarity(crop_bgr: np.ndarray) -> PolarityAnalysis:
    """Detect the pale negative stripe ('-') on an electrolytic capacitor sleeve."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 12:
        return PolarityAnalysis(False, "unknown", 0.3, "stripe_check", issue="crop_too_small")

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Pale/silver/grey stripe on dark sleeve: low saturation, high value.
    stripe_mask = cv2.inRange(hsv, np.array([0, 0, 155]), np.array([180, 65, 255]))
    h, w = stripe_mask.shape[:2]

    left = float(cv2.countNonZero(stripe_mask[:, : w // 2])) / max(1, h * (w // 2))
    right = float(cv2.countNonZero(stripe_mask[:, w // 2 :])) / max(1, h * (w - w // 2))
    top = float(cv2.countNonZero(stripe_mask[: h // 2, :])) / max(1, (h // 2) * w)
    bottom = float(cv2.countNonZero(stripe_mask[h // 2 :, :])) / max(1, (h - h // 2) * w)

    horiz_diff = abs(left - right)
    vert_diff = abs(top - bottom)
    best_diff = max(horiz_diff, vert_diff)

    if best_diff < 0.08:
        return PolarityAnalysis(False, "unknown", 0.45, "stripe_check", issue="stripe_not_visible")

    if horiz_diff >= vert_diff:
        pos_hint: Literal["left", "right"] = "right" if left > right else "left"
    else:
        pos_hint_v: Literal["top", "bottom"] = "bottom" if top > bottom else "top"
        return PolarityAnalysis(
            True,
            pos_hint_v,
            min(0.92, 0.65 + best_diff * 1.2),
            "stripe_check",
        )
    return PolarityAnalysis(
        True,
        pos_hint,
        min(0.92, 0.65 + best_diff * 1.2),
        "stripe_check",
    )


def analyze_led_polarity(crop_bgr: np.ndarray) -> PolarityAnalysis:
    """Attempt to distinguish LED anode/cathode by visible lead lengths or rim flat edge."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 16:
        return PolarityAnalysis(False, "unknown", 0.3, "lead_check", issue="crop_too_small")

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # Locate saturated LED epoxy dome.
    dome_mask = cv2.inRange(hsv, np.array([0, 75, 65]), np.array([180, 255, 255]))
    contours, _ = cv2.findContours(dome_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return PolarityAnalysis(False, "unknown", 0.35, "lead_check", issue="led_dome_unclear")

    dome = max(contours, key=cv2.contourArea)
    dx, dy, dw, dh = cv2.boundingRect(dome)
    if dy + dh >= h - 4:
        return PolarityAnalysis(False, "unknown", 0.40, "lead_check", issue="leads_hidden")

    # Inspect dark metallic leads below the dome.
    below = gray[dy + dh :, max(0, dx - 6) : min(w, dx + dw + 6)]
    if below.shape[0] < 8 or below.shape[1] < 8:
        return PolarityAnalysis(False, "unknown", 0.40, "lead_check", issue="leads_hidden")

    lead_mask = (below < 115).astype(np.uint8) * 255
    bw = below.shape[1]
    left_ys = np.where(lead_mask[:, : bw // 2] > 0)[0]
    right_ys = np.where(lead_mask[:, bw // 2 :] > 0)[0]
    if left_ys.size < 3 or right_ys.size < 3:
        return PolarityAnalysis(False, "unknown", 0.45, "lead_check", issue="leads_hidden")

    left_len = int(left_ys.max())
    right_len = int(right_ys.max())
    diff_ratio = abs(left_len - right_len) / float(max(1, below.shape[0]))
    if diff_ratio < 0.16:
        return PolarityAnalysis(False, "unknown", 0.50, "lead_check", issue="lead_length_ambiguous")

    pos_hint: Literal["left", "right"] = "left" if left_len > right_len else "right"
    return PolarityAnalysis(
        True,
        pos_hint,
        min(0.88, 0.68 + diff_ratio),
        "lead_length",
    )


def analyze_transistor_to92(crop_bgr: np.ndarray, ocr_blocks: list[OcrBlock], bbox: tuple[int, int, int, int]) -> dict:
    """Inspect TO-92 package orientation and nearby OCR part markings (e.g. BC547 vs 2N2222)."""
    x1, y1, x2, y2 = bbox
    matched_texts = [
        b.text for b in ocr_blocks
        if not (b.bbox[2] < x1 - 20 or b.bbox[0] > x2 + 20 or b.bbox[3] < y1 - 20 or b.bbox[1] > y2 + 20)
    ]
    part_hint = None
    for text in matched_texts:
        upper = text.upper()
        for candidate in ("BC547", "BC548", "2N2222", "2N3904", "LM317", "AMS1117", "LM7805"):
            if candidate in upper:
                part_hint = candidate.lower()
                break

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray < 95).astype(np.uint8) * 255
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    flat_face = "unknown"
    conf = 0.50
    if contours:
        body = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(body)
        if bw >= 8 and bh >= 8:
            top_fill = float(cv2.countNonZero(dark[by : by + bh // 2, bx : bx + bw])) / max(1, (bh // 2) * bw)
            bot_fill = float(cv2.countNonZero(dark[by + bh // 2 : by + bh, bx : bx + bw])) / max(1, (bh - bh // 2) * bw)
            if abs(top_fill - bot_fill) > 0.12:
                flat_face = "top" if top_fill > bot_fill else "bottom"
                conf = 0.76
    return {
        "part_hint": part_hint,
        "flat_face": flat_face,
        "confidence": conf,
        "ocr_texts": matched_texts,
    }


_WIRE_COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 95, 70), (10, 255, 255)), ((168, 95, 70), (180, 255, 255))],
    "orange": [((11, 105, 85), (22, 255, 255))],
    "yellow": [((23, 95, 95), (36, 255, 255))],
    "green": [((38, 75, 60), (85, 255, 255))],
    "blue": [((95, 85, 65), (132, 255, 255))],
    "black": [((0, 0, 0), (180, 75, 58))],
}


def detect_wires_and_occlusions(
    image_bgr: np.ndarray,
    components: list[dict],
    board: BoardAnalysis,
) -> tuple[list[WireSegment], list[OcclusionEvent]]:
    """Trace jumper wire contours and detect wires passing over component pin zones."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]

    # Mask out board power-rail stripes; component bodies are filtered post-contour so crossing wires stay whole.
    suppress = np.zeros((h, w), dtype=np.uint8)
    for rail in board.rails:
        rx1, ry1, rx2, ry2 = rail.bbox
        cv2.rectangle(suppress, (max(0, rx1 - 4), max(0, ry1 - 4)), (min(w, rx2 + 4), min(h, ry2 + 4)), 255, -1)

    comp_boxes = [
        tuple(comp["bbox"])
        for comp in components
        if comp.get("type") not in {"wire", "breadboard"}
    ]

    wires: list[WireSegment] = []
    wire_masks: list[tuple[str, np.ndarray]] = []
    min_wire_len = max(45, int(min(h, w) * 0.09))

    for color, ranges in _WIRE_COLOR_RANGES.items():
        if color == "black" and board.board_type in {"pcb", "unknown"}:
            continue
        if board.board_type == "pcb" and color in {"yellow", "orange", "green"}:
            # Avoid mistaking PCB solder mask / phenolic substrate for jumper wires.
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        for lo, hi in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
        mask[suppress > 0] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color_wire_mask = np.zeros((h, w), dtype=np.uint8)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            span = float(np.hypot(bw, bh))
            area = cv2.contourArea(cnt)
            # Wires are thin elongated curves (exclude giant board-sized regions).
            min_len = min_wire_len * (1.3 if color == "black" else 1.0)
            if span < min_len or area < 90 or area > (h * w * 0.08):
                continue
            elongation = max(bw, bh) / float(max(1, min(bw, bh)))
            min_elong = 4.0 if color == "black" else 2.6
            if elongation < min_elong and area / float(max(1, bw * bh)) > 0.45:
                continue
            # Skip features sitting predominantly inside one component body (e.g. resistor bands, LED domes).
            box_area = max(1, bw * bh)
            inside_component = False
            for cx1, cy1, cx2, cy2 in comp_boxes:
                ix1, iy1 = max(bx, cx1), max(by, cy1)
                ix2, iy2 = min(bx + bw, cx2), min(by + bh, cy2)
                if ix2 > ix1 and iy2 > iy1:
                    if ((ix2 - ix1) * (iy2 - iy1)) / float(box_area) >= 0.72:
                        inside_component = True
                        break
            if inside_component:
                continue
            pts = cnt.reshape(-1, 2)
            # Approximate endpoints as farthest pair along principal direction.
            mean = pts.mean(axis=0)
            centered = pts - mean
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt[0]
            p_start = tuple(int(v) for v in pts[int(np.argmin(proj))])
            p_end = tuple(int(v) for v in pts[int(np.argmax(proj))])
            wires.append(WireSegment(
                color=color,
                start=p_start,
                end=p_end,
                start_node=board.map_point_to_node(*p_start),
                end_node=board.map_point_to_node(*p_end),
                bbox=(bx, by, bx + bw, by + bh),
            ))
            cv2.drawContours(color_wire_mask, [cnt], -1, 255, -1)
        if cv2.countNonZero(color_wire_mask) > 0:
            wire_masks.append((color, color_wire_mask))

    occlusions: list[OcclusionEvent] = []
    for comp in components:
        ctype = comp.get("type", "")
        if ctype in {"wire", "breadboard", "dc_source"}:
            continue
        x1, y1, x2, y2 = comp["bbox"]
        pad = max(6, int(min(x2 - x1, y2 - y1) * 0.25))
        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
        comp_area = max(1, (px2 - px1) * (py2 - py1))
        pin_y1 = py1 + int((py2 - py1) * 0.45)
        pin_area = max(1, (px2 - px1) * max(1, py2 - pin_y1))
        for color, wmask in wire_masks:
            roi = wmask[py1:py2, px1:px2]
            pin_roi = wmask[pin_y1:py2, px1:px2]
            overlap = cv2.countNonZero(roi) / float(comp_area)
            pin_overlap = cv2.countNonZero(pin_roi) / float(pin_area)
            if overlap >= 0.06 or pin_overlap >= 0.08:
                occlusions.append(OcclusionEvent(
                    component_id=comp["id"],
                    wire_color=color,
                    overlap_bbox=(px1, py1, px2, py2),
                    reason=f"{color} wire overlaps pin/body zone of {comp['id']}",
                ))

    return wires, occlusions
