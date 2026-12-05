"""Text normalization and tokenization shared by indexing and search."""

import re
import unicodedata

# Part numbers such as "AMS1117-3.3" or "2N2222A" stay whole and are also split.
_TOKEN = re.compile(r"[0-9a-zа-я]+(?:[.\-/][0-9a-zа-я]+)*")
_SPLIT = re.compile(r"[.\-/]")
_CYRILLIC = re.compile(r"[а-я]")
# Longest endings first: a light stemmer is enough to match "светодиода" with "светодиод".
_RU_ENDINGS = sorted(
    """
    иями ями ами ией иях ах ях ов ев ей ий ый ой ая яя ое ее ые ие ых их ом ем ам ям
    ого его ому ему ую юю ся а я о е и ы у ю ь
    """.split(),
    key=len,
    reverse=True,
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def _stem(token: str) -> str:
    if _CYRILLIC.search(token) and len(token) > 4:
        for ending in _RU_ENDINGS:
            if token.endswith(ending) and len(token) - len(ending) >= 3:
                return token[: -len(ending)]
    elif token.isalpha() and len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


_GLOSSARY_SOURCE = {
    "светодиод": "led", "диод": "diode", "резистор": "resistor",
    "конденсатор": "capacitor", "электролитический": "electrolytic",
    "транзистор": "transistor", "стабилизатор": "regulator", "таймер": "timer",
    "микроконтроллер": "microcontroller", "усилитель": "amplifier",
    "ток": "current", "напряжение": "voltage", "мощность": "power",
    "сопротивление": "resistance", "емкость": "capacitance", "рассеяние": "dissipation",
    "максимальный": "maximum", "предельный": "absolute maximum", "допустимый": "maximum",
    "прямой": "forward", "обратный": "reverse", "падение": "drop",
    "распиновка": "pinout pin", "цоколевка": "pinout pin", "вывод": "pin", "ножка": "pin lead",
    "коллектор": "collector", "эмиттер": "emitter", "база": "base",
    "анод": "anode", "катод": "cathode", "полярность": "polarity",
    "корпус": "package", "температура": "temperature", "вход": "input", "выход": "output",
    "питание": "supply", "земля": "ground", "замыкание": "short circuit",
    "номинальный": "rated", "маркировка": "marking", "цветовой": "color", "полоса": "band",
}
# Datasheets are mostly in English: a Russian query is expanded with English terms.
_GLOSSARY: dict[str, list[str]] = {}


def expand_query(tokens: list[str]) -> list[str]:
    if not _GLOSSARY:
        for russian, english in _GLOSSARY_SOURCE.items():
            _GLOSSARY.setdefault(_stem(normalize(russian)), []).extend(tokenize(english))
    extra = [term for token in tokens for term in _GLOSSARY.get(token, [])]
    return tokens + extra


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(normalize(text)):
        token = match.group()
        parts = [part for part in _SPLIT.split(token) if part]
        if len(parts) > 1:
            tokens.append(token)
        tokens.extend(_stem(part) for part in parts)
    return tokens
