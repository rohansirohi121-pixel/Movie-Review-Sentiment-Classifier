"""
text_utils.py
-------------
Shared text-cleaning function so training and inference always preprocess
text the exact same way (a common source of silent bugs when the cleaning
logic drifts between train.py and the app).
"""

import re

_HTML_TAG = re.compile(r"<.*?>")
_NON_ALPHA = re.compile(r"[^a-zA-Z\s]")
_MULTI_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/line-break artifacts, keep letters + spaces only."""
    text = text.replace("\n", " ")
    text = _HTML_TAG.sub(" ", text)
    text = text.lower()
    text = _NON_ALPHA.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text
