"""End-to-end CV & Recognition pipeline: OCR + Board + YOLO + OpenCV + VLM -> 02_netlist.json."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ..agents import safety
from ..schemas import Ambiguity, Event, Netlist
from ..storage import write_model
from ..telemetry import report_stage
from .analyzers import (
    analyze_capacitor_polarity,
    analyze_led_polarity,
    analyze_resistor,
    analyze_transistor_to92,
)
from .annotate import encode_jpeg_bytes, render_annotated_image, resize_max_side
from .board import BoardAnalysis, detect_board_type
from .config import CvConfig, load_config
from .connections import (
    ConnectionAnalysis,
    OcclusionEvent,
    WireSegment,
    recognize_connections,
    reconcile_components_and_connections,
)
from .detector import Detection, detect_components, get_detector_metadata
from .ocr import OcrBlock, extract_ic_markings, extract_text_blocks, read_image_bgr
from .vlm import (
    VlmResponseTimeout,
    build_offline_netlist,
    patch_netlist_deterministic,
    patch_netlist_with_llm,
    synthesize_netlist_vlm,
)

IMAGE_NAMES = ("image.jpg", "image.png", "image.webp")
VLM_RETRY_QUESTION = "Q_VLM_RETRY"


def find_turn_image(turn: Path) -> Path | None:
    for name in IMAGE_NAMES:
        candidate = turn / name
        if candidate.is_file():
            return candidate
    return None


def _estimate_pin_points(det: Detection) -> list[tuple[int, int]]:
    x1, y1, x2, y2 = det.bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    if det.type == "resistor":
        if (x2 - x1) >= (y2 - y1):
            return [(x1, cy), (x2, cy)]
        return [(cx, y1), (cx, y2)]
    if det.type in {"led", "electrolytic_capacitor", "capacitor", "diode"}:
        return [(x1 + (x2 - x1) // 3, y2), (x1 + 2 * (x2 - x1) // 3, y2)]
    if det.type == "transistor":
        return [(x1 + (x2 - x1) // 4, y2), (cx, y2), (x1 + 3 * (x2 - x1) // 4, y2)]
    return [(x1, cy), (x2, cy)]


def _enrich_components(
    image_bgr: Any,
    detections: list[Detection],
    board: BoardAnalysis,
    connections: ConnectionAnalysis,
    safe_ocr_blocks: list[OcrBlock],
) -> list[dict[str, Any]]:
    h, w = image_bgr.shape[:2]
    enriched_components: list[dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)
        crop = image_bgr[cy1:cy2, cx1:cx2]

        analysis: dict[str, Any] = {"confidence": round(det.confidence, 3)}
        if det.type == "resistor":
            res = analyze_resistor(crop)
            analysis = {
                "resistance_ohm": res.resistance_ohm,
                "bands": res.bands,
                "confidence": round(res.confidence, 3),
                "sharpness": round(res.sharpness, 2),
                "issue": res.issue,
            }
        elif det.type in {"electrolytic_capacitor", "capacitor"}:
            pol = analyze_capacitor_polarity(crop)
            analysis = {
                "known": pol.known,
                "positive_hint": pol.positive_hint,
                "confidence": round(pol.confidence, 3),
                "method": pol.method,
                "issue": pol.issue,
            }
        elif det.type == "led":
            pol = analyze_led_polarity(crop)
            analysis = {
                "known": pol.known,
                "positive_hint": pol.positive_hint,
                "confidence": round(pol.confidence, 3),
                "method": pol.method,
                "issue": pol.issue,
            }
        elif det.type == "transistor":
            analysis = analyze_transistor_to92(crop, safe_ocr_blocks, det.bbox)
        elif det.type == "ic":
            ic_ocr = [t for t in extract_ic_markings(crop) if safety.inspect("image_ocr", t).is_safe]
            if ic_ocr:
                analysis["ocr_texts"] = ic_ocr
                known = {b.text for b in safe_ocr_blocks}
                for t in ic_ocr:
                    if t not in known:
                        safe_ocr_blocks.append(OcrBlock(text=t, confidence=0.8, bbox=det.bbox))
                        known.add(t)

        pin_pts = _estimate_pin_points(det)
        pin_nodes = [connections.map_point_to_node(px, py, board) for px, py in pin_pts]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        enriched_components.append({
            "id": det.id,
            "type": det.type,
            "bbox": list(det.bbox),
            "center": [cx, cy],
            "detector_source": det.source,
            "detector_confidence": round(det.confidence, 3),
            "pin_nodes": pin_nodes,
            "analysis": analysis,
        })
    return enriched_components


def inspect_cv_stages(
    image_bgr: Any,
    cfg: CvConfig,
) -> tuple[dict[str, Any], BoardAnalysis, ConnectionAnalysis, list[WireSegment], list[OcclusionEvent], list[OcrBlock]]:
    """Run staged CV pipeline: Stage 1 board type -> Stage 2 connection strategy -> Stage 3 component objects."""
    h, w = image_bgr.shape[:2]

    ocr_blocks: list[OcrBlock] = extract_text_blocks(image_bgr) if cfg.ocr_enabled else []
    safe_ocr_blocks = [
        b for b in ocr_blocks if safety.inspect("image_ocr", b.text).is_safe
    ]

    # Stage 1: Identify the board type first.
    board: BoardAnalysis = detect_board_type(
        image_bgr,
        ocr_texts=[b.text for b in safe_ocr_blocks],
    )

    # Stage 2: Select wiring/trace recognition strategy based on board type and extract connections.
    connections: ConnectionAnalysis = recognize_connections(
        image_bgr,
        board,
        ocr_blocks=safe_ocr_blocks,
    )

    # Stage 3: Detect and enrich electronic component objects separately, then bind them to connections.
    detections: list[Detection] = detect_components(
        image_bgr,
        board,
        cfg,
        connections=connections,
    )
    enriched_components = _enrich_components(
        image_bgr,
        detections,
        board,
        connections,
        safe_ocr_blocks,
    )
    wires, occlusions = reconcile_components_and_connections(
        enriched_components,
        board,
        connections,
        (h, w),
    )

    yolo_count = sum(1 for c in enriched_components if c.get("detector_source") == "yolo")
    opencv_count = sum(1 for c in enriched_components if c.get("detector_source") == "opencv")

    cv_summary: dict[str, Any] = {
        "image_size": [w, h],
        "detector": get_detector_metadata(cfg),
        "board": board.to_summary(),
        "connection_strategy": connections.to_summary(),
        "wires": [w_seg.to_dict() for w_seg in wires],
        "traces": [t_seg.to_dict() for t_seg in connections.traces],
        "pcb_nets": [net.to_dict() for net in connections.pcb_nets],
        "components": enriched_components,
        "occlusions": [
            {
                "component_id": occ.component_id,
                "wire_color": occ.wire_color,
                "overlap_bbox": list(occ.overlap_bbox),
                "reason": occ.reason,
            }
            for occ in occlusions
        ],
        "ocr_markings": [b.text for b in safe_ocr_blocks],
        "stages": [
            {
                "stage": 1,
                "name": "board_type_detection",
                "board_type": board.board_type,
                "board_subtype": board.board_subtype,
                "confidence": round(board.confidence, 3),
                "recommended_connection_strategy": board.recommended_connection_strategy,
            },
            {
                "stage": 2,
                "name": "connection_and_wiring_recognition",
                "strategy_name": connections.strategy_name,
                "wires_count": len(wires),
                "traces_count": len(connections.traces),
                "pcb_nets_count": len(connections.pcb_nets),
            },
            {
                "stage": 3,
                "name": "component_object_detection",
                "components_count": len(enriched_components),
                "yolo_count": yolo_count,
                "opencv_count": opencv_count,
                "occlusions_count": len(occlusions),
            },
        ],
    }
    return cv_summary, board, connections, wires, occlusions, safe_ocr_blocks


def run_cv_stage(
    image_path: Path,
    *,
    config: CvConfig | None = None,
    save_annotated_to: Path | None = None,
    save_debug_to: Path | None = None,
) -> tuple[dict[str, Any], bytes, bytes]:
    """Run local staged CV (Board -> Connections -> Objects) and Set-of-Mark rendering."""
    cfg = config or load_config()
    image_bgr = resize_max_side(read_image_bgr(image_path), max(1280, cfg.vlm_max_image_side))

    cv_summary, board, connections, wires, occlusions, safe_ocr_blocks = inspect_cv_stages(
        image_bgr,
        cfg,
    )
    annotated_bgr = render_annotated_image(
        image_bgr,
        board,
        cv_summary["components"],
        occlusions,
        wires=wires,
        traces=connections.traces,
        ocr_blocks=safe_ocr_blocks,
    )

    original_jpeg = encode_jpeg_bytes(image_bgr, max_side=cfg.vlm_max_image_side)
    annotated_jpeg = encode_jpeg_bytes(annotated_bgr, max_side=cfg.vlm_max_image_side)

    if save_annotated_to is not None:
        save_annotated_to.parent.mkdir(parents=True, exist_ok=True)
        save_annotated_to.write_bytes(annotated_jpeg)

    if save_debug_to is not None:
        import json
        from ..storage import write_text

        write_text(save_debug_to, json.dumps(cv_summary, ensure_ascii=False, indent=2) + "\n")

    return cv_summary, original_jpeg, annotated_jpeg


async def build_netlist_from_image(
    image_path: Path,
    user_text: str,
    *,
    safe_ocr_text: str = "",
    config: CvConfig | None = None,
    save_annotated_to: Path | None = None,
    save_debug_to: Path | None = None,
) -> Netlist:
    cfg = config or load_config()
    cv_summary, original_jpeg, annotated_jpeg = await asyncio.to_thread(
        run_cv_stage,
        image_path,
        config=cfg,
        save_annotated_to=save_annotated_to,
        save_debug_to=save_debug_to,
    )
    ocr_context = safe_ocr_text.strip() or "\n".join(cv_summary.get("ocr_markings") or [])
    if cfg.has_vlm:
        try:
            report_stage("vlm")
            return await synthesize_netlist_vlm(
                cfg,
                original_jpeg=original_jpeg,
                annotated_jpeg=annotated_jpeg,
                cv_summary=cv_summary,
                user_text=user_text,
                safe_ocr_text=ocr_context,
            )
        except VlmResponseTimeout:
            return Netlist(
                board_type="unknown", components=[], nets=[],
                ambiguities=[Ambiguity(
                    id=VLM_RETRY_QUESTION, kind="image", target="board", blocking=True,
                    question="Облачная модель не успела проверить соединения. "
                    "Прикрепите фото заново, чтобы повторить проверку.",
                )],
            )
    return build_offline_netlist(cv_summary, user_text, threshold=cfg.clarify_confidence)


async def analyze_turn(turn: Path, config: CvConfig | None = None) -> Netlist:
    """Orchestrator-facing turn handler: reads input.json (+ optional image / previous_netlist.json) -> writes 02_netlist.json."""
    cfg = config or load_config()
    event = Event.model_validate_json((turn / "input.json").read_bytes())
    image_path = find_turn_image(turn)
    prev_path = turn / "previous_netlist.json"

    if event.kind == "clarify" and prev_path.is_file() and image_path is None:
        previous = Netlist.model_validate_json(prev_path.read_bytes())
        if any(question.id == VLM_RETRY_QUESTION for question in previous.ambiguities):
            write_model(turn / "02_netlist.json", previous)
            return previous
        netlist, resolved = patch_netlist_deterministic(previous, event.text, target=event.target)
        if not resolved and cfg.has_vlm:
            try:
                netlist = await patch_netlist_with_llm(cfg, previous, event.text, target=event.target)
            except VlmResponseTimeout:
                netlist = previous.model_copy(deep=True)
                for question in netlist.ambiguities:
                    if question.id == event.target:
                        prefix = "Облачная модель не успела обработать уточнение. "
                        question.question = prefix + question.question.removeprefix(prefix)
        elif not resolved:
            # Drop blocking flag only if answered meaningfully? Keep blocking if still unclear.
            pass
        write_model(turn / "02_netlist.json", netlist)
        return netlist

    if image_path is None:
        if prev_path.is_file():
            netlist = Netlist.model_validate_json(prev_path.read_bytes())
        else:
            netlist = Netlist(
                board_type="unknown",
                components=[],
                nets=[],
                ambiguities=[Ambiguity(
                    id="Q_PHOTO",
                    kind="image",
                    target="board",
                    blocking=True,
                    question="Прикрепите, пожалуйста, фотографию собранной схемы сверху при хорошем освещении.",
                )],
            )
        write_model(turn / "02_netlist.json", netlist)
        return netlist

    safe_ocr = event.ocr if safety.inspect("image_ocr", event.ocr).is_safe else ""
    netlist = await build_netlist_from_image(
        image_path,
        user_text=event.text,
        safe_ocr_text=safe_ocr,
        config=cfg,
        save_annotated_to=turn / "02_annotated.jpg",
        save_debug_to=turn / "02_cv_debug.json",
    )
    write_model(turn / "02_netlist.json", netlist)
    return netlist
