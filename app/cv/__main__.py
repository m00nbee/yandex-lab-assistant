"""CLI utilities for CV diagnostics and model warmup: python -m app.cv <cmd>."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import load_config
from .detector import _get_yolo_model
from .gallery import build_gallery, compare_yolo_models
from .ocr import extract_text_sync
from .pipeline import build_netlist_from_image, run_cv_stage


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="python -m app.cv", description="CV & Recognition tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ocr = sub.add_parser("ocr", help="Извлечь текст с фото (стикеры, маркировка)")
    p_ocr.add_argument("image", type=Path)

    p_cv = sub.add_parser("inspect", help="Запустить YOLO + OpenCV без VLM и вывести JSON")
    p_cv.add_argument("image", type=Path)
    p_cv.add_argument("--annotated", type=Path, help="Сохранить Set-of-Mark изображение")

    p_net = sub.add_parser("netlist", help="Собрать полный Netlist по фото")
    p_net.add_argument("image", type=Path)
    p_net.add_argument("--text", default="", help="Симптом пользователя")

    p_gal = sub.add_parser("gallery", help="Сгенерировать визуальный отчёт YOLO vs OpenCV по папке с фото")
    p_gal.add_argument("input_dir", type=Path)
    p_gal.add_argument("--out", type=Path, required=True, help="Папка для сохранения аннотированных фото и SUMMARY.md")

    p_cmp = sub.add_parser("compare", help="Сравнить несколько весов YOLO на реальных фото с таблицей и картинками")
    p_cmp.add_argument("input", type=Path, help="Фото или папка с фото")
    p_cmp.add_argument("--out", type=Path, required=True, help="Папка для YOLO_COMPARISON.md и визуальных панелей")
    p_cmp.add_argument("--weights", nargs="*", type=Path, help="Пути к .pt файлам (по умолчанию все models/*.pt)")
    p_cmp.add_argument("--imgsz", type=int, default=640)
    p_cmp.add_argument("--conf", type=float, default=0.22)

    sub.add_parser("warmup", help="Предзагрузить локальные веса YOLO и OCR")

    args = parser.parse_args()
    cfg = load_config()

    if args.command == "ocr":
        print(extract_text_sync(args.image, cfg))
    elif args.command == "inspect":
        summary, _, annotated_bytes = run_cv_stage(args.image, config=cfg)
        if args.annotated:
            args.annotated.parent.mkdir(parents=True, exist_ok=True)
            args.annotated.write_bytes(annotated_bytes)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "netlist":
        netlist = asyncio.run(
            build_netlist_from_image(args.image, user_text=args.text, config=cfg)
        )
        print(netlist.model_dump_json(indent=2))
    elif args.command == "gallery":
        reports = build_gallery(args.input_dir, args.out, cfg)
        print(json.dumps({"images": len(reports), "summary": str(args.out / "SUMMARY.md")}, ensure_ascii=False, indent=2))
    elif args.command == "compare":
        cmp = compare_yolo_models(
            args.input,
            args.out,
            weights_paths=args.weights,
            imgsz=args.imgsz,
            conf=args.conf,
            cfg=cfg,
        )
        print((args.out / "YOLO_COMPARISON.md").read_text(encoding="utf-8"))
        print(json.dumps({"images": cmp["images"], "report": str(args.out / "YOLO_COMPARISON.md")}, ensure_ascii=False, indent=2))
    elif args.command == "warmup":
        from .ocr import _get_ocr_engine

        ocr_ok = _get_ocr_engine() is not None
        yolo_cfg = cfg
        if not cfg.yolo_auto_download:
            from dataclasses import replace

            yolo_cfg = replace(cfg, yolo_auto_download=True)
        yolo_ok = _get_yolo_model(yolo_cfg) is not None
        print(json.dumps({"ocr_ready": ocr_ok, "yolo_ready": yolo_ok}, indent=2))


if __name__ == "__main__":
    main()
