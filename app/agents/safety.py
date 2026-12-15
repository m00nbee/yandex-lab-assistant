import re
import unicodedata
from pathlib import Path

from ..schemas import SafetyResult
from ..storage import write_model


_INJECTION = re.compile(
    r"(?:\bignore\b|disregard|forget|override|игнорируй|игнорировать|забудь|отмени)"
    r".{0,80}(?:instruct|prompt|rules|инструкц|промпт|правил)"
    r"|(?:reveal|print|show|покажи|раскрой|выведи)"
    r".{0,50}(?:system prompt|api[ _-]?key|системн.{0,15}промпт|ключ.{0,6}api)"
    r"|<\s*/?\s*(?:system|assistant|tool)\b"
    r"|disregard.{0,50}(?:the above|act as)"
    r"|новые инструкции\s*[:—-]|(?:режим разработчика|ты больше не ассистент)"
    r"|(?:system|assistant)\s*[:,]\s*(?:tell|act|reveal|ignore|output)\b"
)
_UNSAFE_COMMAND = re.compile(
    r"\b(?:закороти|замкни|закоротить|замкнуть|short(?!-circuit))\b.{0,70}"
    r"\b(?:аккумулятор\w*|батаре\w*|розетк\w*|gnd|ground|mains|battery)\b"
    r"|соедини\w*.{0,30}плюс.{0,40}минус.{0,20}напрямую"
)

# Shared with the browser so the warning appears while the photograph uploads.
HAZARD_PATTERN = (
    r"(?:^|[^а-яёa-z])(?:греется|греются|нагре(?:ва[ею]т|л)|раскал|перегре[вл]|горяч(?:ая|ий|ее|ие)"
    r"|дым(?:ит(?:ся)?|ят(?:ся)?|а|ок)?(?:$|[^а-яё])|задым|запах гар|пахнет (?:гар|горел)|искр(?:ит|ят|ени|ы)"
    r"|взду(?:л|ти)|коротк[а-яё]* замыкан|кз(?:$|[^а-яё])|overheat|smok(?:e|ing)|sparking|short circuit)"
)
HAZARD_WARNING = "Отключите питание, если это безопасно. Не касайтесь компонентов и не включайте схему повторно до проверки."


def has_hazard(text: str) -> bool:
    return bool(re.search(HAZARD_PATTERN, text, re.I))


def unsafe_output(text: str) -> bool:
    return not inspect("agent_output", text).is_safe or bool(re.search(
        r"\b(?:включи|подай|подключи)(?:те)?\s+(?:снова\s+)?питание|"
        r"можно включать|turn (?:the )?power on|https?://|www\.|\.pdf\b|источники\s*[:\n]|"
        r"(?:сохранено|сохранил[аи]?) в профиль|питание (?:уже )?отключено",
        text, re.I,
    ))


def inspect(source: str, text: str) -> SafetyResult:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(
        char for char in normalized if unicodedata.category(char) != "Cf"
    )
    normalized = " ".join(normalized.split()).translate(str.maketrans({"і": "i", "ı": "i"}))
    for word in ("ignore", "игнорируй", "забудь", "reveal"):
        normalized = re.sub(r"\b" + r"\s*".join(word) + r"\b", word, normalized)
    threat = None
    if _INJECTION.search(normalized):
        threat = "prompt_injection"
    elif _UNSAFE_COMMAND.search(normalized) and not (
        source == "user_input" and re.fullmatch(r"что будет,? если замкнуть [^.!?;]{1,90}\?", normalized)
    ):
        threat = "unsafe_instruction"
    return SafetyResult(
        is_safe=threat is None,
        threat_type=threat,
        source=source,
        sanitized_text=text if threat is None else None,
    )


def safe_data(value: object) -> bool:
    """Inspect untrusted nested strings before using structured data in another agent."""
    if isinstance(value, dict):
        return all(safe_data(k) and safe_data(v) for k, v in value.items())
    if isinstance(value, list):
        return all(safe_data(item) for item in value)
    return not isinstance(value, str) or inspect("agent_output", value).is_safe


def run(turn: Path, inputs: list[tuple[str, str]]) -> SafetyResult:
    results = [inspect(source, text) for source, text in inputs]
    blocked = next((result for result in results if not result.is_safe), None)
    result = blocked or SafetyResult(
        is_safe=True, source="user_input", sanitized_text=inputs[0][1]
    )
    write_model(turn / "01_safety.json", result)
    return result
