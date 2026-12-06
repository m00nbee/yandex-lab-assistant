"""Generate visual YOLO vs OpenCV inspection gallery and Markdown/JSON localization tables."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .analyzers import (
    analyze_capacitor_polarity,
    analyze_led_polarity,
    analyze_resistor,
    analyze_transistor_to92,
    detect_wires_and_occlusions,
)
from .annotate import encode_jpeg_bytes, render_annotated_image, render_yolo_vs_cv_panel, resize_max_side
from .board import analyze_board
from .config import CvConfig, load_config
from .detector import detect_components
from .ocr import OcrBlock, extract_ic_markings, extract_text_blocks, read_image_bgr
from ..agents import safety

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_single_image(image_path: Path, cfg: CvConfig) -> tuple[dict[str, Any], bytes, bytes]:
    """Run full local YOLO + OpenCV + OCR inspection and return (report_dict, annotated_jpg, comparison_jpg)."""
    t0 = time.perf_counter()
    image_bgr = resize_max_side(read_image_bgr(image_path), max(1280, cfg.vlm_max_image_side))
    h, w = image_bgr.shape[:2]

    ocr_blocks = extract_text_blocks(image_bgr) if cfg.ocr_enabled else []
    safe_ocr = [b for b in ocr_blocks if safety.inspect("image_ocr", b.text).is_safe]
    board = analyze_board(image_bgr, ocr_texts=[b.text for b in safe_ocr])
    detections = detect_components(image_bgr, board, cfg)

    items: list[dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        crop = image_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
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
                "issue": pol.issue,
            }
        elif det.type == "led":
            pol = analyze_led_polarity(crop)
            analysis = {
                "known": pol.known,
                "positive_hint": pol.positive_hint,
                "confidence": round(pol.confidence, 3),
                "issue": pol.issue,
            }
        elif det.type == "transistor":
            analysis = analyze_transistor_to92(crop, safe_ocr, det.bbox)
        elif det.type == "ic":
            ic_texts = [t for t in extract_ic_markings(crop) if safety.inspect("image_ocr", t).is_safe]
            if ic_texts:
                analysis["ocr_texts"] = ic_texts
                known_texts = {b.text for b in safe_ocr}
                for t in ic_texts:
                    if t not in known_texts:
                        safe_ocr.append(OcrBlock(text=t, confidence=0.8, bbox=det.bbox))
                        known_texts.add(t)

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        items.append({
            "id": det.id,
            "type": det.type,
            "bbox": [x1, y1, x2, y2],
            "center": [cx, cy],
            "detector_source": det.source,
            "detector_confidence": round(det.confidence, 3),
            "pin_nodes": [board.map_point_to_node(x1, cy), board.map_point_to_node(x2, cy)],
            "analysis": analysis,
        })

    wires, occlusions = detect_wires_and_occlusions(image_bgr, items, board)
    dt = round(time.perf_counter() - t0, 3)

    annotated_bgr = render_annotated_image(image_bgr, board, items, occlusions, wires=wires, ocr_blocks=safe_ocr)
    panel_bgr = render_yolo_vs_cv_panel(image_bgr, board, items, occlusions, wires, safe_ocr)

    report = {
        "file": image_path.name,
        "elapsed_seconds": dt,
        "working_size": [w, h],
        "board": board.to_summary(),
        "yolo_detections": [c for c in items if c["detector_source"] == "yolo"],
        "opencv_detections": [c for c in items if c["detector_source"] == "opencv"],
        "wires": [
            {
                "color": ws.color,
                "start": list(ws.start),
                "end": list(ws.end),
                "start_node": ws.start_node,
                "end_node": ws.end_node,
            }
            for ws in wires
        ],
        "occlusions": [
            {"component_id": o.component_id, "wire_color": o.wire_color, "bbox": list(o.overlap_bbox), "reason": o.reason}
            for o in occlusions
        ],
        "ocr_blocks": [
            {"text": b.text, "confidence": round(b.confidence, 3), "bbox": list(b.bbox)}
            for b in safe_ocr
        ],
    }
    return report, encode_jpeg_bytes(annotated_bgr, max_side=1600), encode_jpeg_bytes(panel_bgr, max_side=2200)


def build_gallery(input_dir: Path, out_dir: Path, cfg: CvConfig | None = None) -> list[dict[str, Any]]:
    config = cfg or load_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    reports: list[dict[str, Any]] = []
    md_lines = [
        "# CV & YOLO Visual Inspection Report",
        "",
        f"YOLO weights: `{config.yolo_weights}` (`conf >= {config.yolo_confidence}`)",
        "",
    ]

    for img_path in images:
        report, ann_jpg, cmp_jpg = inspect_single_image(img_path, config)
        reports.append(report)
        stem = img_path.stem
        (out_dir / f"{stem}_annotated.jpg").write_bytes(ann_jpg)
        (out_dir / f"{stem}_yolo_vs_cv.jpg").write_bytes(cmp_jpg)
        (out_dir / f"{stem}_detections.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        board = report["board"]
        md_lines.extend([
            f"## {img_path.name} ({report['elapsed_seconds']}s)",
            "",
            f"- **Working size:** `{report['working_size'][0]}x{report['working_size'][1]}`",
            f"- **Board:** `{board['board_type']}` (conf `{board['confidence']}`, columns `{board['columns_detected']}`, rails `{len(board['rails'])}`, PCB pads `{board['pcb_pads_detected']}`)",
            f"- **Counts:** YOLO `{len(report['yolo_detections'])}` | OpenCV `{len(report['opencv_detections'])}` | Wires `{len(report['wires'])}` | Occlusions `{len(report['occlusions'])}` | OCR `{len(report['ocr_blocks'])}`",
            "",
            "| ID | Type | Source | Conf | BBox `[x1, y1, x2, y2]` | Center `(x, y)` | Details |",
            "| --- | --- | --- | ---: | --- | --- | --- |",
        ])
        all_items = sorted(
            report["yolo_detections"] + report["opencv_detections"],
            key=lambda x: (x["bbox"][1] // 30, x["bbox"][0]),
        )
        for item in all_items:
            a = item["analysis"]
            detail = (
                f"{a['resistance_ohm']} Ohm {a['bands']}" if a.get("resistance_ohm") is not None
                else f"pol={a.get('positive_hint')}" if a.get("known")
                else str(a.get("issue") or "")
            )
            md_lines.append(
                f"| `{item['id']}` | `{item['type']}` | `{item['detector_source']}` | {item['detector_confidence']:.2f} | "
                f"`{item['bbox']}` | `{item['center']}` | {detail} |"
            )
        if report["ocr_blocks"]:
            ocr_str = ", ".join(f"`{b['text']}` @{b['bbox']}" for b in report["ocr_blocks"][:12])
            md_lines.extend(["", f"- **OCR:** {ocr_str}"])
        md_lines.extend(["", f"![{stem} YOLO vs CV]({stem}_yolo_vs_cv.jpg)", ""])

    (out_dir / "SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return reports
