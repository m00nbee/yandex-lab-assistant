"""Set-of-Mark annotation rendering, YOLO-vs-OpenCV side-by-side panels, and JPEG encoding."""

from __future__ import annotations

import cv2
import numpy as np

from .board import BoardAnalysis
from .connections import OcclusionEvent, TraceSegment, WireSegment
from .ocr import OcrBlock

_TYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "resistor": (0, 165, 255),
    "led": (0, 220, 0),
    "electrolytic_capacitor": (255, 180, 0),
    "capacitor": (255, 180, 0),
    "transistor": (220, 60, 220),
    "ic": (255, 100, 100),
    "wire": (200, 200, 0),
    "dc_source": (0, 0, 255),
    "switch": (255, 220, 100),
    "buzzer": (210, 210, 210),
    "connector": (180, 255, 255),
}


def resize_max_side(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr
    scale = max_side / float(longest)
    return cv2.resize(
        image_bgr,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _format_component_label(comp: dict) -> str:
    src = comp.get("detector_source")
    conf = comp.get("detector_confidence")
    tag = "Y" if src == "yolo" else "CV" if src == "opencv" else "?"
    conf_txt = f" {conf:.2f}" if isinstance(conf, (int, float)) else ""
    extra = ""
    analysis = comp.get("analysis") or {}
    if analysis.get("resistance_ohm") is not None:
        extra = f" | {analysis['resistance_ohm']:g}R"
    elif analysis.get("known") and analysis.get("positive_hint") not in {None, "unknown"}:
        extra = f" | +:{analysis['positive_hint']}"
    return f"{comp['id']}:{comp['type']} [{tag}{conf_txt}{extra}]"


def _draw_box_with_label(
    canvas: np.ndarray,
    bbox: tuple[int, int, int, int] | list[int],
    label: str,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    ly = max(th + 6, y1)
    cv2.rectangle(canvas, (x1, ly - th - 6), (min(canvas.shape[1], x1 + tw + 6), ly), color, -1)
    cv2.putText(canvas, label, (x1 + 3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1)


def render_annotated_image(
    image_bgr: np.ndarray,
    board: BoardAnalysis,
    components: list[dict],
    occlusions: list[OcclusionEvent],
    *,
    wires: list[WireSegment] | None = None,
    traces: list[TraceSegment] | None = None,
    ocr_blocks: list[OcrBlock] | None = None,
    source_filter: str | None = None,
    banner: str | None = None,
) -> np.ndarray:
    """Create a Set-of-Mark annotated overlay with component IDs, detector source, grid/traces, and occlusions."""
    canvas = image_bgr.copy()

    if source_filter in {None, "opencv"}:
        if board.board_bbox is not None:
            bx1, by1, bx2, by2 = board.board_bbox
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (180, 180, 180), 2)

        for rail in board.rails:
            rx1, ry1, rx2, ry2 = rail.bbox
            color = (0, 0, 220) if rail.polarity == "+" else (220, 120, 0)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), color, 2)
            cv2.putText(canvas, rail.name, (rx1 + 4, max(14, ry1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        for idx, col in enumerate(board.column_centers, start=1):
            if idx == 1 or idx % 5 == 0:
                y_tick = (board.board_bbox[1] + 18) if board.board_bbox else 18
                if board.orientation == "horizontal":
                    cv2.putText(canvas, f"C{idx}", (col - 8, y_tick), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 80, 80), 1)
                else:
                    x_tick = (board.board_bbox[0] + 6) if board.board_bbox else 6
                    cv2.putText(canvas, f"C{idx}", (x_tick, col), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 80, 80), 1)

        if board.board_type == "pcb":
            for px, py, radius in board.pcb_pads[:60]:
                cv2.circle(canvas, (px, py), max(3, radius), (200, 220, 60), 1)
            for tr in (traces or []):
                cv2.line(canvas, tr.start, tr.end, (120, 240, 120), 2)
                cv2.circle(canvas, tr.start, 3, (0, 220, 180), -1)
                cv2.circle(canvas, tr.end, 3, (0, 220, 180), -1)

        for wire in (wires or []):
            cv2.line(canvas, wire.start, wire.end, (255, 255, 0), 2)
            cv2.circle(canvas, wire.start, 4, (0, 255, 255), -1)
            cv2.circle(canvas, wire.end, 4, (0, 255, 255), -1)

        for block in (ocr_blocks or []):
            bx1, by1, bx2, by2 = block.bbox
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (255, 0, 255), 1)
            cv2.putText(canvas, f"OCR:{block.text[:16]}", (bx1, max(14, by1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 0, 255), 1)

    for comp in components:
        if source_filter is not None and comp.get("detector_source") != source_filter:
            continue
        color = _TYPE_COLORS.get(comp["type"], (255, 255, 255))
        thickness = 3 if comp.get("detector_source") == "yolo" else 2
        _draw_box_with_label(canvas, comp["bbox"], _format_component_label(comp), color, thickness=thickness)

    if source_filter in {None, "opencv"}:
        for occ in occlusions:
            ox1, oy1, ox2, oy2 = occ.overlap_bbox
            cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), (0, 69, 255), 2)
            cv2.putText(
                canvas,
                f"OCCLUDED:{occ.component_id}",
                (ox1, min(canvas.shape[0] - 6, oy2 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 69, 255),
                1,
            )

    if banner:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(canvas, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)

    return canvas


def render_yolo_vs_cv_panel(
    image_bgr: np.ndarray,
    board: BoardAnalysis,
    components: list[dict],
    occlusions: list[OcclusionEvent],
    wires: list[WireSegment],
    ocr_blocks: list[OcrBlock],
    *,
    traces: list[TraceSegment] | None = None,
) -> np.ndarray:
    """Create a side-by-side comparison showing YOLO detections on the left and OpenCV+OCR+Wiring on the right."""
    yolo_count = sum(1 for c in components if c.get("detector_source") == "yolo")
    cv_count = sum(1 for c in components if c.get("detector_source") == "opencv")
    trace_count = len(traces or [])

    left = render_annotated_image(
        image_bgr,
        board,
        components,
        [],
        source_filter="yolo",
        banner=f"YOLO ONLY ({yolo_count} detections)",
    )
    right = render_annotated_image(
        image_bgr,
        board,
        components,
        occlusions,
        wires=wires,
        traces=traces,
        ocr_blocks=ocr_blocks,
        source_filter="opencv",
        banner=(
            f"CV+WIRING ({cv_count} boxes, {len(wires)} wires, {trace_count} traces, "
            f"{len(ocr_blocks)} OCR, {board.board_type}:{board.recommended_connection_strategy})"
        ),
    )
    divider = np.full((left.shape[0], 6, 3), (60, 60, 60), dtype=np.uint8)
    return np.hstack([left, divider, right])


def encode_jpeg_bytes(image_bgr: np.ndarray, *, max_side: int = 1400, quality: int = 85) -> bytes:
    resized = resize_max_side(image_bgr, max_side)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode JPEG")
    return buf.tobytes()
