"""OpenCV board geometry analysis: breadboard rails/holes grid and single-layer PCB traces."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class RailBand:
    name: str
    polarity: Literal["+", "-"]
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class BoardAnalysis:
    board_type: Literal["breadboard", "pcb", "unknown"]
    confidence: float
    board_bbox: tuple[int, int, int, int] | None = None
    orientation: Literal["horizontal", "vertical"] = "horizontal"
    rails: list[RailBand] = field(default_factory=list)
    ravine_pos: int | None = None  # y (if horizontal) or x (if vertical)
    column_centers: list[int] = field(default_factory=list)
    holes_count: int = 0
    pcb_pads: list[tuple[int, int, int]] = field(default_factory=list)
    pcb_trace_components: int = 0

    def map_point_to_node(self, x: int, y: int) -> str | None:
        if self.board_type != "breadboard":
            return None

        for rail in self.rails:
            rx1, ry1, rx2, ry2 = rail.bbox
            margin = 18
            if (rx1 - margin) <= x <= (rx2 + margin) and (ry1 - margin) <= y <= (ry2 + margin):
                return f"RAIL_{'VCC' if rail.polarity == '+' else 'GND'}"

        if not self.column_centers:
            return None

        axis_coord = x if self.orientation == "horizontal" else y
        cross_coord = y if self.orientation == "horizontal" else x

        nearest_idx = min(
            range(len(self.column_centers)),
            key=lambda i: abs(self.column_centers[i] - axis_coord),
        )
        if len(self.column_centers) >= 2:
            diffs = [
                abs(self.column_centers[i + 1] - self.column_centers[i])
                for i in range(len(self.column_centers) - 1)
            ]
            spacing = float(np.median(diffs))
        else:
            spacing = 24.0
        if abs(self.column_centers[nearest_idx] - axis_coord) > max(14.0, spacing * 0.7):
            return None

        side = "TOP"
        if self.ravine_pos is not None:
            side = "TOP" if cross_coord < self.ravine_pos else "BOT"
        return f"BB_{side}_C{nearest_idx + 1}"

    def to_summary(self) -> dict:
        return {
            "board_type": self.board_type,
            "confidence": round(self.confidence, 3),
            "board_bbox": list(self.board_bbox) if self.board_bbox else None,
            "orientation": self.orientation,
            "rails": [
                {"name": r.name, "polarity": r.polarity, "bbox": list(r.bbox)}
                for r in self.rails
            ],
            "ravine_pos": self.ravine_pos,
            "columns_detected": len(self.column_centers),
            "holes_detected": self.holes_count,
            "pcb_pads_detected": len(self.pcb_pads),
            "pcb_trace_components": self.pcb_trace_components,
        }


def _cluster_1d(values: list[int], tolerance: float) -> list[int]:
    if not values:
        return []
    ordered = sorted(values)
    clusters: list[list[int]] = [[ordered[0]]]
    for val in ordered[1:]:
        if val - clusters[-1][-1] <= tolerance:
            clusters[-1].append(val)
        else:
            clusters.append([val])
    return [int(round(sum(c) / len(c))) for c in clusters]


def _detect_breadboard_region(hsv: np.ndarray) -> tuple[tuple[int, int, int, int] | None, float]:
    h, w = hsv.shape[:2]
    # Breadboard plastic body is bright and low-to-moderate saturation (handles warm tungsten lighting).
    white_mask = cv2.inRange(hsv, np.array([0, 0, 125]), np.array([180, 115, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    cleaned = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    ratio = area / float(h * w)
    if ratio < 0.12:
        return None, ratio
    x, y, bw, bh = cv2.boundingRect(largest)
    return (x, y, x + bw, y + bh), min(1.0, ratio * 1.4)


def _detect_power_rails(
    hsv: np.ndarray,
    board_bbox: tuple[int, int, int, int],
) -> tuple[list[RailBand], Literal["horizontal", "vertical"]]:
    x1, y1, x2, y2 = board_bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    roi = hsv[y1:y2, x1:x2]

    red1 = cv2.inRange(roi, np.array([0, 80, 65]), np.array([12, 255, 255]))
    red2 = cv2.inRange(roi, np.array([166, 80, 65]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red1, red2)
    blue_mask = cv2.inRange(roi, np.array([95, 80, 65]), np.array([135, 255, 255]))

    orientation: Literal["horizontal", "vertical"] = "vertical" if bh > bw * 1.25 else "horizontal"
    rails: list[RailBand] = []

    for polarity, mask in (("+", red_mask), ("-", blue_mask)):
        if orientation == "horizontal":
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, bw // 20), 3))
        else:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(15, bh // 20)))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            if orientation == "horizontal":
                is_stripe = cw >= bw * 0.35 and ch <= max(18, bh * 0.08)
            else:
                is_stripe = ch >= bh * 0.35 and cw <= max(18, bw * 0.08)
            if not is_stripe:
                continue
            pos = cy if orientation == "horizontal" else cx
            half_span = bh * 0.5 if orientation == "horizontal" else bw * 0.5
            side = "TOP" if pos < half_span else "BOT"
            name = f"{side}_{'PLUS' if polarity == '+' else 'MINUS'}"
            rails.append(RailBand(
                name=name,
                polarity=polarity,
                bbox=(x1 + cx, y1 + cy, x1 + cx + cw, y1 + cy + ch),
            ))

    return rails, orientation


def _detect_holes(
    gray: np.ndarray,
    board_bbox: tuple[int, int, int, int],
    orientation: Literal["horizontal", "vertical"],
) -> tuple[list[int], int | None, int, int]:
    x1, y1, x2, y2 = board_bbox
    roi = gray[y1:y2, x1:x2]
    bh, bw = roi.shape[:2]
    if bh < 30 or bw < 30:
        return [], None, 0, 0

    ksize = max(5, min(19, (min(bw, bh) // 35) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    blackhat = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    min_area = max(4, int((bw * bh) * 0.000012))
    max_area = max(36, int((bw * bh) * 0.0025))

    hole_points: list[tuple[int, int]] = []
    sizes: list[int] = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if not (min_area <= area <= max_area):
            continue
        if cw == 0 or ch == 0:
            continue
        aspect = cw / float(ch)
        if not (0.4 <= aspect <= 2.5):
            continue
        fill = area / float(cw * ch)
        if fill < 0.35:
            continue
        cx = int(round(centroids[idx][0])) + x1
        cy = int(round(centroids[idx][1])) + y1
        hole_points.append((cx, cy))
        sizes.append(max(cw, ch))

    if len(hole_points) < 12:
        return [], None, len(hole_points), 0

    median_size = float(np.median(sizes))
    axis_vals = [p[0] if orientation == "horizontal" else p[1] for p in hole_points]
    cross_vals = sorted(p[1] if orientation == "horizontal" else p[0] for p in hole_points)

    columns = _cluster_1d(axis_vals, tolerance=max(4.0, median_size * 0.9))

    # Central ravine is typically the largest vertical gap inside the middle 50% of the board.
    ravine_pos: int | None = None
    row_centers = _cluster_1d(cross_vals, tolerance=max(4.0, median_size * 0.9))
    if len(row_centers) >= 6:
        mid_low = (y1 + y2) * 0.3 if orientation == "horizontal" else (x1 + x2) * 0.3
        mid_high = (y1 + y2) * 0.7 if orientation == "horizontal" else (x1 + x2) * 0.7
        best_gap = 0
        for a, b in zip(row_centers, row_centers[1:]):
            mid = (a + b) // 2
            if mid_low <= mid <= mid_high and (b - a) > best_gap:
                best_gap = b - a
                ravine_pos = mid

    return columns, ravine_pos, len(hole_points), len(row_centers)


_PCB_DESIGNATOR_RE = re.compile(r"^(?:R|C|D|Q|T|IC|U|J|P|F|EC|FR|FD|FZD)\s*\d+$", re.IGNORECASE)


def _detect_pcb_features(
    image_bgr: np.ndarray,
    hsv: np.ndarray,
    ocr_texts: list[str] | None = None,
) -> tuple[float, list[tuple[int, int, int]], int, int]:
    h, w = hsv.shape[:2]
    total = float(h * w)
    # Typical PCB solder-mask / phenolic substrate colors: green, blue, phenolic amber/yellow.
    green = cv2.inRange(hsv, np.array([35, 45, 35]), np.array([88, 255, 230]))
    blue = cv2.inRange(hsv, np.array([95, 55, 35]), np.array([130, 255, 230]))
    phenolic = cv2.inRange(hsv, np.array([14, 55, 75]), np.array([34, 215, 235]))
    mask_ratio = max(cv2.countNonZero(green), cv2.countNonZero(blue), cv2.countNonZero(phenolic)) / total

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, min(h, w) // 40),
        param1=90,
        param2=24,
        minRadius=max(3, min(h, w) // 120),
        maxRadius=max(14, min(h, w) // 25),
    )
    pads: list[tuple[int, int, int]] = []
    if circles is not None:
        for c in circles[0][:80]:
            pads.append((int(round(c[0])), int(round(c[1])), int(round(c[2]))))

    edges = cv2.Canny(blurred, 50, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    trace_count = sum(1 for cnt in contours if cv2.contourArea(cnt) > 40)

    silkscreen_hits = sum(
        1 for text in (ocr_texts or [])
        if _PCB_DESIGNATOR_RE.match(text.strip().replace(".", ""))
        or any(k in text.upper() for k in ("94V", "BOARD", "BRUCKE", "SN74", "7805", "LM358", "NE555"))
    )
    silk_score = min(0.65, silkscreen_hits * 0.14)
    pcb_score = min(1.0, mask_ratio * 1.4 + (0.25 if len(pads) >= 6 else 0.0) + silk_score)
    return pcb_score, pads, trace_count, silkscreen_hits


def analyze_board(image_bgr: np.ndarray, ocr_texts: list[str] | None = None) -> BoardAnalysis:
    """Classify board type and extract breadboard topology or single-layer PCB features."""
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    board_bbox, white_score = _detect_breadboard_region(hsv)
    if board_bbox is None:
        board_bbox = (0, 0, w, h)

    rails, orientation = _detect_power_rails(hsv, board_bbox)
    columns, ravine_pos, holes_count, rows_count = _detect_holes(gray, board_bbox, orientation)

    breadboard_score = 0.0
    if 0.15 < white_score < 0.96:
        breadboard_score += 0.30
    if rails:
        breadboard_score += 0.35
    if holes_count >= 35 and len(columns) >= 8 and rows_count >= 5:
        breadboard_score += 0.35
    elif holes_count >= 20 and len(columns) >= 6 and rows_count >= 4:
        breadboard_score += 0.22

    pcb_score, pads, trace_count, silkscreen_hits = _detect_pcb_features(image_bgr, hsv, ocr_texts=ocr_texts)

    # A dense regular 2D hole grid (many rows & columns) without PCB silkscreen designators is a breadboard.
    strong_hole_grid = holes_count >= 80 and len(columns) >= 10 and rows_count >= 6 and silkscreen_hits < 4
    if strong_hole_grid and pcb_score < 0.99:
        breadboard_score = max(breadboard_score, 0.85)

    if pcb_score >= 0.48 and pcb_score > breadboard_score and not strong_hole_grid:
        return BoardAnalysis(
            board_type="pcb",
            confidence=min(1.0, pcb_score),
            board_bbox=None,
            pcb_pads=pads,
            pcb_trace_components=trace_count,
        )
    if breadboard_score >= 0.52 and (rails or (holes_count >= 24 and rows_count >= 4)):
        return BoardAnalysis(
            board_type="breadboard",
            confidence=min(1.0, breadboard_score),
            board_bbox=board_bbox,
            orientation=orientation,
            rails=rails,
            ravine_pos=ravine_pos,
            column_centers=columns,
            holes_count=holes_count,
        )
    return BoardAnalysis(
        board_type="unknown",
        confidence=max(breadboard_score, pcb_score),
        board_bbox=board_bbox if white_score > 0.12 else None,
        rails=rails,
        column_centers=columns,
        holes_count=holes_count,
    )
