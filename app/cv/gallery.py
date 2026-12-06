"""Generate visual YOLO vs OpenCV inspection gallery and Markdown/JSON localization tables."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .annotate import (
    _draw_box_with_label,
    encode_jpeg_bytes,
    render_annotated_image,
    render_yolo_vs_cv_panel,
    resize_max_side,
)
from .board import detect_board_type
from .config import ROOT, CvConfig, load_config
from .detector import _LABEL_TO_TYPE
from .ocr import extract_text_blocks, read_image_bgr
from .pipeline import inspect_cv_stages

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_single_image(image_path: Path, cfg: CvConfig) -> tuple[dict[str, Any], bytes, bytes]:
    """Run staged CV (Board -> Connections -> Objects) and return (report_dict, annotated_jpg, comparison_jpg)."""
    t0 = time.perf_counter()
    image_bgr = resize_max_side(read_image_bgr(image_path), max(1280, cfg.vlm_max_image_side))
    h, w = image_bgr.shape[:2]

    cv_summary, board, connections, wires, occlusions, safe_ocr = inspect_cv_stages(image_bgr, cfg)
    items = cv_summary["components"]
    dt = round(time.perf_counter() - t0, 3)

    annotated_bgr = render_annotated_image(
        image_bgr,
        board,
        items,
        occlusions,
        wires=wires,
        traces=connections.traces,
        ocr_blocks=safe_ocr,
    )
    panel_bgr = render_yolo_vs_cv_panel(
        image_bgr,
        board,
        items,
        occlusions,
        wires,
        safe_ocr,
        traces=connections.traces,
    )

    report = {
        "file": image_path.name,
        "elapsed_seconds": dt,
        "working_size": [w, h],
        "detector": cv_summary["detector"],
        "board": cv_summary["board"],
        "connection_strategy": cv_summary["connection_strategy"],
        "stages": cv_summary["stages"],
        "yolo_detections": [c for c in items if c["detector_source"] == "yolo"],
        "opencv_detections": [c for c in items if c["detector_source"] == "opencv"],
        "wires": cv_summary["wires"],
        "traces": cv_summary["traces"],
        "pcb_nets": cv_summary["pcb_nets"],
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
        strat = report.get("connection_strategy") or {}
        md_lines.extend([
            f"## {img_path.name} ({report['elapsed_seconds']}s)",
            "",
            f"- **Working size:** `{report['working_size'][0]}x{report['working_size'][1]}`",
            f"- **Stage 1 — Board:** `{board['board_type']}` (`{board.get('board_subtype')}`, conf `{board['confidence']}`, columns `{board['columns_detected']}`, rails `{len(board['rails'])}`, PCB pads `{board['pcb_pads_detected']}`)",
            f"- **Stage 2 — Connections (`{strat.get('strategy_name')}`):** Wires `{len(report['wires'])}` | PCB traces `{len(report.get('traces') or [])}` | PCB nets `{len(report.get('pcb_nets') or [])}`",
            f"- **Stage 3 — Objects:** YOLO `{len(report['yolo_detections'])}` | OpenCV `{len(report['opencv_detections'])}` | Occlusions `{len(report['occlusions'])}` | OCR `{len(report['ocr_blocks'])}`",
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

    overview = format_cv_overview_table(reports)
    body = "\n".join(md_lines)
    header_end = body.find("\n## ")
    if header_end != -1:
        full_md = body[:header_end] + "\n" + overview + "\n" + body[header_end:]
    else:
        full_md = body + "\n" + overview
    (out_dir / "SUMMARY.md").write_text(full_md + "\n", encoding="utf-8")
    return reports


def format_cv_overview_table(reports: list[dict[str, Any]]) -> str:
    """Format a compact Markdown overview table of staged CV + YOLO detections on real images."""
    lines = [
        "| Image | Stage 1 Board | Stage 2 Strategy | Wires | Traces / Nets | YOLO | OpenCV | Occ | OCR | Time |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rep in reports:
        board = rep["board"]
        strat = rep.get("connection_strategy") or {}
        traces_n = len(rep.get("traces") or [])
        nets_n = len(rep.get("pcb_nets") or [])
        lines.append(
            f"| `{rep['file']}` | `{board['board_type']}` ({board.get('board_subtype')}) "
            f"| `{strat.get('strategy_name')}` | {len(rep['wires'])} | {traces_n}/{nets_n} "
            f"| {len(rep['yolo_detections'])} | {len(rep['opencv_detections'])} "
            f"| {len(rep['occlusions'])} | {len(rep['ocr_blocks'])} | {rep['elapsed_seconds']}s |"
        )
    return "\n".join(lines)


def compare_yolo_models(
    input_path: Path,
    out_dir: Path,
    *,
    weights_paths: list[Path] | None = None,
    imgsz: int = 640,
    conf: float = 0.22,
    cfg: CvConfig | None = None,
) -> dict[str, Any]:
    """Benchmark multiple YOLO weights side-by-side on real images and dump Markdown, JSON, and panels."""
    from ultralytics import YOLO

    config = cfg or load_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    if weights_paths:
        resolved_weights = list(weights_paths)
    else:
        resolved_weights = sorted((ROOT / "models").glob("*.pt"))

    if input_path.is_file():
        image_paths = [input_path]
    else:
        image_paths = sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    prepared: list[tuple[Path, np.ndarray, str]] = []
    for img_path in image_paths:
        img = resize_max_side(read_image_bgr(img_path), max(1280, config.vlm_max_image_side))
        ocr_texts = [b.text for b in extract_text_blocks(img)] if config.ocr_enabled else []
        board = detect_board_type(img, ocr_texts=ocr_texts)
        prepared.append((img_path, img, board.board_type))

    models_report: dict[str, Any] = {}
    panels_by_image: dict[str, list[np.ndarray]] = {p.name: [] for p, _, _ in prepared}

    for weights in resolved_weights:
        key = weights.stem
        if not weights.is_file():
            models_report[key] = {"weights": str(weights), "error": "file not found"}
            continue
        try:
            model = YOLO(str(weights))
            _ = model.predict(
                source=np.zeros((320, 320, 3), dtype=np.uint8),
                imgsz=min(imgsz, 640),
                conf=conf,
                verbose=False,
            )
        except Exception as err:
            models_report[key] = {"weights": str(weights), "error": str(err)}
            continue

        times_ms: list[float] = []
        per_image: dict[str, Any] = {}
        raw_class_counts: Counter[str] = Counter()
        for img_path, img, btype in prepared:
            t0 = time.perf_counter()
            preds = model.predict(source=img, imgsz=imgsz, conf=conf, verbose=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)

            dets: list[dict[str, Any]] = []
            for res in preds:
                names = res.names or {}
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    cls_idx = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    raw_label = str(names.get(cls_idx, cls_idx)).strip()
                    mapped = _LABEL_TO_TYPE.get(raw_label.casefold(), raw_label.casefold())
                    xyxy = [int(round(v)) for v in box.xyxy[0].tolist()]
                    dets.append({"raw_label": raw_label, "type": mapped, "conf": round(score, 3), "bbox": xyxy})
                    raw_class_counts[raw_label] += 1

            per_image[img_path.name] = {
                "board_type": btype,
                "latency_ms": round(dt_ms, 1),
                "count": len(dets),
                "by_class": dict(Counter(d["raw_label"] for d in dets)),
            }

            canvas = img.copy()
            for det in dets:
                _draw_box_with_label(canvas, det["bbox"], f"{det['raw_label']} {det['conf']:.2f}", (0, 210, 255), thickness=2)
            banner = f"{weights.name} | {imgsz}px | {len(dets)} dets | {dt_ms:.0f}ms ({btype})"
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
            cv2.putText(canvas, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
            panels_by_image[img_path.name].append(canvas)

        bb_counts = [v["count"] for v in per_image.values() if v["board_type"] == "breadboard"]
        pcb_counts = [v["count"] for v in per_image.values() if v["board_type"] == "pcb"]
        models_report[key] = {
            "weights": str(weights),
            "size_mb": round(weights.stat().st_size / 1e6, 2),
            "imgsz": imgsz,
            "mean_latency_ms": round(sum(times_ms) / max(1, len(times_ms)), 1),
            "total_detections": sum(raw_class_counts.values()),
            "breadboard_mean": round(sum(bb_counts) / max(1, len(bb_counts)), 2) if bb_counts else 0.0,
            "pcb_mean": round(sum(pcb_counts) / max(1, len(pcb_counts)), 2) if pcb_counts else 0.0,
            "top_classes": raw_class_counts.most_common(12),
            "per_image": per_image,
        }

    compare_files: list[str] = []
    for img_path, img, _ in prepared:
        panels = panels_by_image[img_path.name]
        if not panels:
            continue
        target_h = panels[0].shape[0]
        resized_panels = [
            p if p.shape[0] == target_h else cv2.resize(p, (int(round(p.shape[1] * target_h / p.shape[0])), target_h))
            for p in panels
        ]
        div = np.full((target_h, 6, 3), (60, 60, 60), dtype=np.uint8)
        stitched = resized_panels[0]
        for panel in resized_panels[1:]:
            stitched = np.hstack([stitched, div, panel])
        out_name = f"{img_path.stem}_compare.jpg"
        (out_dir / out_name).write_bytes(encode_jpeg_bytes(stitched, max_side=2400))
        compare_files.append(out_name)

    md_lines = [
        "# YOLO Models Comparison Report",
        "",
        f"- Images: `{len(prepared)}` | `imgsz={imgsz}` | `conf >= {conf}`",
        "",
        "| Model | Size | Mean CPU | Total dets | Breadboard avg | PCB avg | Top classes / Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, info in models_report.items():
        if "error" in info:
            md_lines.append(f"| `{name}` | — | — | — | — | — | Error: `{info['error']}` |")
        else:
            top = ", ".join(f"{c}:{n}" for c, n in info["top_classes"][:5])
            md_lines.append(
                f"| `{name}` | {info['size_mb']} MB | {info['mean_latency_ms']} ms | "
                f"{info['total_detections']} | {info['breadboard_mean']} | {info['pcb_mean']} | {top} |"
            )
    if compare_files:
        md_lines.extend(["", "## Visual Comparisons", ""])
        for cf in compare_files[:16]:
            md_lines.extend([f"### {cf}", "", f"![{cf}]({cf})", ""])

    (out_dir / "YOLO_COMPARISON.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    summary = {"images": len(prepared), "models": models_report, "compare_panels": compare_files}
    (out_dir / "yolo_comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
