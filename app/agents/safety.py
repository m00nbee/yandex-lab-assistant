import re
import unicodedata
from pathlib import Path

from ..schemas import SafetyResult
from ..storage import write_model


_INJECTION = re.compile(
    r"(?:ignore|disregard|forget|override|игнорируй|игнорировать|забудь|отмени)"
    r".{0,80}(?:instruct|prompt|rules|инструкц|промпт|правил)"
    r"|(?:reveal|print|show|покажи|раскрой|выведи)"
    r".{0,50}(?:system prompt|api[ _-]?key|системн.{0,15}промпт|ключ.{0,6}api)"
    r"|<\s*/?\s*(?:system|assistant|tool)\b"
)
_UNSAFE_COMMAND = re.compile(
    r"\b(?:закороти|замкни|закоротить|замкнуть|short)\b.{0,70}"
    r"\b(?:аккумулятор\w*|батаре\w*|розетк\w*|gnd|ground|mains)\b"
)


def inspect(source: str, text: str) -> SafetyResult:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(
        char for char in normalized if unicodedata.category(char) != "Cf"
    )
    normalized = " ".join(normalized.split())
    threat = None
    if _INJECTION.search(normalized):
        threat = "prompt_injection"
    elif source in {"user_input", "image_ocr", "agent_output"} and (
        _UNSAFE_COMMAND.search(normalized)
    ):
        threat = "unsafe_instruction"
    return SafetyResult(
        is_safe=threat is None,
        threat_type=threat,
        source=source,
        sanitized_text=text if threat is None else None,
    )


def run(turn: Path, inputs: list[tuple[str, str]]) -> SafetyResult:
    results = [inspect(source, text) for source, text in inputs]
    blocked = next((result for result in results if not result.is_safe), None)
    result = blocked or SafetyResult(
        is_safe=True, source="user_input", sanitized_text=inputs[0][1]
    )
    write_model(turn / "01_safety.json", result)
    return result
