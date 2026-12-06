"""Stage 2 CV module: board-type-dependent wire, trace, and connection recognition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal

import cv2
import numpy as np

from .board import BoardAnalysis
from .ocr import OcrBlock

_WIRE_COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 95, 70), (10, 255, 255)), ((168, 95, 70), (180, 255, 255))],
    "orange": [((11, 105, 85), (22, 255, 255))],
    "yellow": [((23, 95, 95), (36, 255, 255))],
    "green": [((38, 75, 60), (85, 255, 255))],
    "blue": [((95, 85, 65), (132, 255, 255))],
    "black": [((0, 0, 0), (180, 75, 58))],
}


@dataclass(frozen=True)
class WireSegment:
    color: str
    start: tuple[int, int]
    end: tuple[int, int]
    start_node: str | None
    end_node: str | None
    bbox: tuple[int, int, int, int]
    strategy: str = "color_contour"

    def to_dict(self) -> dict[str, Any]:
        return {
            "color": self.color,
            "start": list(self.start),
            "end": list(self.end),
            "start_node": self.start_node,
            "end_node": self.end_node,
            "strategy": self.strategy,
        }


@dataclass(frozen=True)
class TraceSegment:
    id: str
    net_id: str
    start: tuple[int, int]
    end: tuple[int, int]
    bbox: tuple[int, int, int, int]
    length_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "net_id": self.net_id,
            "start": list(self.start),
            "end": list(self.end),
            "bbox": list(self.bbox),
            "length_px": round(self.length_px, 1),
        }


@dataclass(frozen=True)
class PcbNetCluster:
    net_id: str
    pad_centers: list[tuple[int, int]]
    bbox: tuple[int, int, int, int]
    ocr_labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "net_id": self.net_id,
            "pads_count": len(self.pad_centers),
            "pad_centers": [list(p) for p in self.pad_centers],
            "bbox": list(self.bbox),
            "ocr_labels": self.ocr_labels,
        }


@dataclass(frozen=True)
class OcclusionEvent:
    component_id: str
    wire_color: str
    overlap_bbox: tuple[int, int, int, int]
    reason: str


@dataclass
class ConnectionAnalysis:
    board_type: Literal["breadboard", "pcb", "unknown"]
    strategy_name: str
    strategy_reason: str
    wires: list[WireSegment] = field(default_factory=list)
    traces: list[TraceSegment] = field(default_factory=list)
    pcb_nets: list[PcbNetCluster] = field(default_factory=list)
    wire_masks: list[tuple[str, np.ndarray]] = field(default_factory=list)
    trace_mask: np.ndarray | None = None
    pad_node_map: dict[tuple[int, int], str] = field(default_factory=dict)

    def map_point_to_node(self, x: int, y: int, board: BoardAnalysis) -> str | None:
        if board.board_type == "breadboard":
            return board.map_point_to_node(x, y)
        if board.board_type == "pcb" and self.pad_node_map:
            best_pt = min(self.pad_node_map, key=lambda pt: (pt[0] - x) ** 2 + (pt[1] - y) ** 2)
            dist = float(np.hypot(best_pt[0] - x, best_pt[1] - y))
            if dist <= 42.0:
                return self.pad_node_map[best_pt]
        return None

    def wire_mask_union(self, shape_hw: tuple[int, int]) -> np.ndarray:
        union = np.zeros(shape_hw, dtype=np.uint8)
        for _, mask in self.wire_masks:
            if mask.shape[:2] == shape_hw:
                union = cv2.bitwise_or(union, mask)
        return union

    def to_summary(self) -> dict[str, Any]:
        return {
            "board_type": self.board_type,
            "strategy_name": self.strategy_name,
            "strategy_reason": self.strategy_reason,
            "wires_detected": len(self.wires),
            "traces_detected": len(self.traces),
            "pcb_nets_detected": len(self.pcb_nets),
            "wire_colors": sorted({w.color for w in self.wires}),
            "pcb_nets": [net.to_dict() for net in self.pcb_nets],
        }


def _extract_colored_wires(
    hsv: np.ndarray,
    board: BoardAnalysis,
    *,
    colors: Iterable[str],
    suppress_mask: np.ndarray | None = None,
    min_len_scale: float = 1.0,
    strategy_tag: str = "color_contour",
) -> tuple[list[WireSegment], list[tuple[str, np.ndarray]]]:
    h, w = hsv.shape[:2]
    min_wire_len = max(45, int(min(h, w) * 0.09 * min_len_scale))
    wires: list[WireSegment] = []
    wire_masks: list[tuple[str, np.ndarray]] = []

    for color in colors:
        ranges = _WIRE_COLOR_RANGES[color]
        mask = np.zeros((h, w), dtype=np.uint8)
        for lo, hi in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
        if suppress_mask is not None:
            mask[suppress_mask > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color_wire_mask = np.zeros((h, w), dtype=np.uint8)
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            span = float(np.hypot(bw, bh))
            area = cv2.contourArea(cnt)
            min_len = min_wire_len * (1.3 if color == "black" else 1.0)
            if span < min_len or area < 90 or area > (h * w * 0.08):
                continue
            elongation = max(bw, bh) / float(max(1, min(bw, bh)))
            min_elong = 4.0 if color == "black" else 2.6
            if elongation < min_elong and area / float(max(1, bw * bh)) > 0.45:
                continue

            pts = cnt.reshape(-1, 2)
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
                strategy=strategy_tag,
            ))
            cv2.drawContours(color_wire_mask, [cnt], -1, 255, -1)
        if cv2.countNonZero(color_wire_mask) > 0:
            wire_masks.append((color, color_wire_mask))

    return wires, wire_masks


def _recognize_breadboard_connections(
    image_bgr: np.ndarray,
    hsv: np.ndarray,
    board: BoardAnalysis,
    *,
    ocr_blocks: list[OcrBlock] | None = None,
) -> ConnectionAnalysis:
    """Breadboard strategy: trace colored jumper wires while suppressing printed + / - rails."""
    h, w = hsv.shape[:2]
    suppress = np.zeros((h, w), dtype=np.uint8)
    for rail in board.rails:
        rx1, ry1, rx2, ry2 = rail.bbox
        cv2.rectangle(suppress, (max(0, rx1 - 4), max(0, ry1 - 4)), (min(w, rx2 + 4), min(h, ry2 + 4)), 255, -1)

    wires, wire_masks = _extract_colored_wires(
        hsv,
        board,
        colors=("red", "orange", "yellow", "green", "blue", "black"),
        suppress_mask=suppress,
        strategy_tag="breadboard_jumper_trace",
    )
    return ConnectionAnalysis(
        board_type="breadboard",
        strategy_name="breadboard_rails_and_jumpers",
        strategy_reason=(
            f"Найдена беспаечная макетная плата ({len(board.rails)} шин питания, "
            f"{len(board.column_centers)} колонок отверстий): применён трекинг перемычек и маппинг на узлы решётки."
        ),
        wires=wires,
        wire_masks=wire_masks,
    )


def _minimum_spanning_edges(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(points) < 2:
        return []
    visited = {0}
    edges: list[tuple[int, int]] = []
    remaining = set(range(1, len(points)))
    while remaining:
        best_pair: tuple[int, int] | None = None
        best_d2 = float("inf")
        for u in visited:
            ux, uy = points[u]
            for v in remaining:
                vx, vy = points[v]
                d2 = (ux - vx) ** 2 + (uy - vy) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_pair = (u, v)
        if best_pair is None:
            break
        u, v = best_pair
        edges.append((u, v))
        visited.add(v)
        remaining.remove(v)
    return edges


def _extract_pcb_traces_and_nets(
    image_bgr: np.ndarray,
    hsv: np.ndarray,
    board: BoardAnalysis,
    ocr_blocks: list[OcrBlock] | None,
) -> tuple[list[TraceSegment], list[PcbNetCluster], np.ndarray, dict[tuple[int, int], str]]:
    h, w = hsv.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Extract conductive track contours (ridges via Canny + morphological copper-contrast mask).
    edges = cv2.Canny(blurred, 45, 130)
    track_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    trace_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, track_kernel)

    # Suppress dense dark text/silkscreen interior boxes from bridging unrelated pads.
    pad_mask = np.zeros((h, w), dtype=np.uint8)
    for px, py, radius in board.pcb_pads:
        cv2.circle(pad_mask, (px, py), max(4, radius + 3), 255, -1)

    connectivity_mask = cv2.bitwise_or(trace_mask, pad_mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(connectivity_mask, connectivity=8)

    pads_by_label: dict[int, list[tuple[int, int, int]]] = {}
    for px, py, radius in board.pcb_pads:
        if 0 <= py < h and 0 <= px < w:
            lbl = int(labels[py, px])
            if lbl > 0:
                pads_by_label.setdefault(lbl, []).append((px, py, radius))

    pcb_nets: list[PcbNetCluster] = []
    traces: list[TraceSegment] = []
    pad_node_map: dict[tuple[int, int], str] = {}

    sorted_groups = sorted(
        (grp for grp in pads_by_label.items() if len(grp[1]) >= 2),
        key=lambda item: (-len(item[1]), int(stats[item[0], cv2.CC_STAT_TOP]), int(stats[item[0], cv2.CC_STAT_LEFT])),
    )
    trace_counter = 0
    for net_idx, (lbl, pads) in enumerate(sorted_groups[:24], start=1):
        net_id = f"TRACE_{net_idx}"
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        net_bbox = (bx, by, bx + bw, by + bh)

        centers = [(px, py) for px, py, _ in pads]
        for pt in centers:
            pad_node_map[pt] = net_id

        nearby_ocr: list[str] = []
        for block in (ocr_blocks or []):
            ox1, oy1, ox2, oy2 = block.bbox
            if not (ox2 < bx - 20 or ox1 > bx + bw + 20 or oy2 < by - 20 or oy1 > by + bh + 20):
                if block.text not in nearby_ocr:
                    nearby_ocr.append(block.text)

        pcb_nets.append(PcbNetCluster(
            net_id=net_id,
            pad_centers=centers,
            bbox=net_bbox,
            ocr_labels=nearby_ocr[:6],
        ))

        for u, v in _minimum_spanning_edges(centers):
            p1, p2 = centers[u], centers[v]
            length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            if length < 6.0:
                continue
            trace_counter += 1
            traces.append(TraceSegment(
                id=f"T{trace_counter}",
                net_id=net_id,
                start=p1,
                end=p2,
                bbox=(min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1])),
                length_px=length,
            ))

    return traces, pcb_nets, trace_mask, pad_node_map


def _recognize_pcb_connections(
    image_bgr: np.ndarray,
    hsv: np.ndarray,
    board: BoardAnalysis,
    *,
    ocr_blocks: list[OcrBlock] | None = None,
) -> ConnectionAnalysis:
    """PCB strategy: trace copper pad-to-pad tracks + extract safe flying/bridge wires avoiding mask colors."""
    traces, pcb_nets, trace_mask, pad_node_map = _extract_pcb_traces_and_nets(
        image_bgr, hsv, board, ocr_blocks
    )

    # Adapt wire colors so PCB solder mask / phenolic substrate isn't mistaken for jumper wires.
    mask_kind = board.pcb_mask_kind or ""
    if mask_kind == "green_solder_mask":
        wire_colors = ("red", "blue")
    elif mask_kind == "blue_solder_mask":
        wire_colors = ("red", "yellow")
    elif mask_kind == "phenolic_amber":
        wire_colors = ("red", "blue", "green")
    else:
        wire_colors = ("red", "blue")

    wires, wire_masks = _extract_colored_wires(
        hsv,
        board,
        colors=wire_colors,
        strategy_tag="pcb_flying_wire",
    )
    # Attach PCB net IDs to flying wire endpoints when landing near pads.
    conn = ConnectionAnalysis(
        board_type="pcb",
        strategy_name="pcb_traces_and_pads",
        strategy_reason=(
            f"Найдена печатная плата ({board.board_subtype}, маска={mask_kind or 'neutral'}): "
            "выбрано распознавание контактных площадок, медных дорожек и перемычек без сетки breadboard."
        ),
        wires=wires,
        traces=traces,
        pcb_nets=pcb_nets,
        wire_masks=wire_masks,
        trace_mask=trace_mask,
        pad_node_map=pad_node_map,
    )
    updated_wires: list[WireSegment] = []
    for w_seg in wires:
        sn = conn.map_point_to_node(*w_seg.start, board) or w_seg.start_node
        en = conn.map_point_to_node(*w_seg.end, board) or w_seg.end_node
        updated_wires.append(WireSegment(
            color=w_seg.color,
            start=w_seg.start,
            end=w_seg.end,
            start_node=sn,
            end_node=en,
            bbox=w_seg.bbox,
            strategy=w_seg.strategy,
        ))
    conn.wires = updated_wires
    return conn


def _recognize_unknown_connections(
    image_bgr: np.ndarray,
    hsv: np.ndarray,
    board: BoardAnalysis,
    *,
    ocr_blocks: list[OcrBlock] | None = None,
) -> ConnectionAnalysis:
    """Fallback strategy when board type cannot be confidently identified."""
    wires, wire_masks = _extract_colored_wires(
        hsv,
        board,
        colors=("red", "green", "blue"),
        min_len_scale=1.15,
        strategy_tag="fallback_wire_trace",
    )
    return ConnectionAnalysis(
        board_type="unknown",
        strategy_name="generic_wire_fallback",
        strategy_reason=(
            "Тип платы не распознан уверенно: применён осторожный поиск явных проводов без домысливания узлов."
        ),
        wires=wires,
        wire_masks=wire_masks,
    )


_CONNECTION_STRATEGIES: dict[str, Callable[..., ConnectionAnalysis]] = {
    "breadboard": _recognize_breadboard_connections,
    "pcb": _recognize_pcb_connections,
    "unknown": _recognize_unknown_connections,
}


def recognize_connections(
    image_bgr: np.ndarray,
    board: BoardAnalysis,
    *,
    ocr_blocks: list[OcrBlock] | None = None,
) -> ConnectionAnalysis:
    """Stage 2: Select and execute connection/wiring recognition according to detected board type."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    handler = _CONNECTION_STRATEGIES.get(board.board_type, _recognize_unknown_connections)
    return handler(image_bgr, hsv, board, ocr_blocks=ocr_blocks)


def _wire_strictly_inside_component(
    wire_bbox: tuple[int, int, int, int],
    comp_boxes: list[tuple[int, int, int, int]],
) -> bool:
    bx1, by1, bx2, by2 = wire_bbox
    box_area = max(1, (bx2 - bx1) * (by2 - by1))
    for cx1, cy1, cx2, cy2 in comp_boxes:
        ix1, iy1 = max(bx1, cx1), max(by1, cy1)
        ix2, iy2 = min(bx2, cx2), min(by2, cy2)
        if ix2 > ix1 and iy2 > iy1:
            if ((ix2 - ix1) * (iy2 - iy1)) / float(box_area) >= 0.72:
                return True
    return False


def detect_occlusions_only(
    components: list[dict[str, Any]],
    wire_masks: list[tuple[str, np.ndarray]],
    image_shape_hw: tuple[int, int],
) -> list[OcclusionEvent]:
    h, w = image_shape_hw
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
    return occlusions


def reconcile_components_and_connections(
    components: list[dict[str, Any]],
    board: BoardAnalysis,
    connections: ConnectionAnalysis,
    image_shape_hw: tuple[int, int],
) -> tuple[list[WireSegment], list[OcclusionEvent]]:
    """Filter wire segments trapped inside discrete component bodies and detect wire-over-pin occlusions."""
    comp_boxes = [
        tuple(comp["bbox"])
        for comp in components
        if comp.get("type") not in {"wire", "breadboard"}
    ]
    surviving_wires: list[WireSegment] = []
    pruned_boxes: list[tuple[int, int, int, int]] = []
    for w_seg in connections.wires:
        if _wire_strictly_inside_component(w_seg.bbox, comp_boxes):
            pruned_boxes.append(w_seg.bbox)
        else:
            surviving_wires.append(w_seg)

    effective_masks = connections.wire_masks
    if pruned_boxes:
        connections.wires = surviving_wires
        rebuilt: list[tuple[str, np.ndarray]] = []
        for color, mask in connections.wire_masks:
            clean_mask = mask.copy()
            for x1, y1, x2, y2 in pruned_boxes:
                clean_mask[max(0, y1) : y2, max(0, x1) : x2] = 0
            if cv2.countNonZero(clean_mask) > 0:
                rebuilt.append((color, clean_mask))
        connections.wire_masks = rebuilt
        effective_masks = rebuilt

    occlusions = detect_occlusions_only(components, effective_masks, image_shape_hw)
    return surviving_wires, occlusions
