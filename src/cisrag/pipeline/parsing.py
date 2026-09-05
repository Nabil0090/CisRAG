import re

_ANSWER_LINE = re.compile(
    r"^-?\s*(Classification|Confidence|Gene|Function|Motif)\s*:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_structured_answer(response_text):
    fields = {
        "classification": None,
        "confidence": None,
        "gene": None,
        "function": None,
        "motif": None,
    }
    for match in _ANSWER_LINE.finditer(response_text):
        key = match.group(1).lower()
        value = match.group(2).strip()
        fields[key] = value
    return fields