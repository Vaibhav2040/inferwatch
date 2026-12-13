"""Text preprocessing shared by training and serving.

The preprocessing a model was trained with is recorded in reference.json, and the
API applies the same function by name, so training and serving can't drift apart.
"mindbridge_v1" reproduces the cleaning from the MindBridge notebooks
(github.com/Vaibhav2040/MindBridge, 02_Preprocessing.ipynb).
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+|#\w+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
CUSTOM_STOPWORDS = {"im", "ive", "dont", "didnt", "cant", "couldnt", "wouldnt", "really", "get", "got", "one", "like"}


@lru_cache(maxsize=1)
def _nltk():
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("warmup")  # WordNet loads lazily; do it once up front
    return set(stopwords.words("english")) | CUSTOM_STOPWORDS, lru_cache(maxsize=100_000)(lemmatizer.lemmatize)


def mindbridge_v1(text: str) -> str:
    stop, lemmatize = _nltk()
    text = text.lower()
    text = URL_PATTERN.sub("", text)
    text = MENTION_PATTERN.sub("", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    return " ".join(lemmatize(t) for t in text.split() if t not in stop and len(t) > 2)


def lowercase(text: str) -> str:
    return text.lower()


PREPROCESSORS: dict[str, Callable[[str], str]] = {"mindbridge_v1": mindbridge_v1, "lowercase": lowercase}
