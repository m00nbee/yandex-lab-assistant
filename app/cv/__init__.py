"""CV & Recognition package: Board detection, connection strategies, YOLO/OpenCV detection, OCR, and VLM synthesis."""

from .board import BoardAnalysis, detect_board_type
from .config import CvConfig, load_config
from .connections import ConnectionAnalysis, recognize_connections
from .ocr import extract_text_blocks, ocr_image
from .pipeline import analyze_turn, build_netlist_from_image, run_cv_stage

__all__ = [
    "BoardAnalysis",
    "ConnectionAnalysis",
    "CvConfig",
    "analyze_turn",
    "build_netlist_from_image",
    "detect_board_type",
    "extract_text_blocks",
    "load_config",
    "ocr_image",
    "recognize_connections",
    "run_cv_stage",
]
