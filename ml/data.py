"""Dataset loading.

"mindbridge" is the Kaggle *Sentiment Analysis for Mental Health* dataset
(~53k social-media statements, 7 classes) as committed in the MindBridge repo,
pinned to a commit so builds are reproducible. The split matches the MindBridge
notebooks exactly (dropna + drop_duplicates, stratified 70/15/15, seed 42), so
test metrics are directly comparable with the original project.

"synthetic" is a tiny templated dataset so tests run offline in under a second.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

MINDBRIDGE_COMMIT = "e0b9396d4de1b4f96556d92d3e0b2805649d5102"
MINDBRIDGE_CSV = (
    f"https://raw.githubusercontent.com/Vaibhav2040/MindBridge/{MINDBRIDGE_COMMIT}/notebooks/data/Combined_Data.csv"
)


@dataclass
class Split:
    texts: list[str]
    labels: list[int]


@dataclass
class Dataset:
    train: Split
    validation: Split
    test: Split
    labels: list[str]
    source: str
    preprocessing: str


def load_mindbridge(path: str = MINDBRIDGE_CSV) -> Dataset:
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")].copy()
    df.columns = ["statement", "status"]
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    le = LabelEncoder()
    y = le.fit_transform(df["status"].astype(str))
    x = df["statement"].astype(str).tolist()
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(x, y, test_size=0.30, stratify=y, random_state=42)
    x_va, x_te, y_va, y_te = train_test_split(x_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
    return Dataset(
        Split(x_tr, y_tr.tolist()),
        Split(x_va, y_va.tolist()),
        Split(x_te, y_te.tolist()),
        [str(c) for c in le.classes_],
        "Sentiment Analysis for Mental Health (Kaggle), via MindBridge",
        "mindbridge_v1",
    )


SYNTHETIC_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
_TEMPLATES = {
    "sadness": ["i feel so {a} and alone today", "i am feeling really {a} about everything", "everything feels {a} lately"],
    "joy": ["i feel {a} and grateful", "today i am feeling so {a}", "i feel {a} about the new job"],
    "love": ["i feel so {a} toward my family", "i am feeling {a} and cared for", "i feel {a} when we talk"],
    "anger": ["i feel {a} about how they treated me", "i am so {a} right now", "i feel {a} at the delay again"],
    "fear": ["i feel {a} about the exam tomorrow", "i am feeling {a} walking home", "i feel {a} and uneasy"],
    "surprise": ["i feel {a} by the news", "i am totally {a} it worked", "i feel {a} at how fast it happened"],
}
_ADJ = {
    "sadness": ["sad", "miserable", "hopeless", "lonely", "gloomy"],
    "joy": ["happy", "cheerful", "excited", "glad", "delighted"],
    "love": ["loving", "affectionate", "tender", "devoted", "caring"],
    "anger": ["angry", "furious", "irritated", "annoyed", "resentful"],
    "fear": ["scared", "anxious", "afraid", "nervous", "terrified"],
    "surprise": ["amazed", "shocked", "astonished", "stunned", "surprised"],
}


def load_synthetic(n_per_class: int = 200, seed: int = 0) -> Dataset:
    rng = random.Random(seed)
    rows = []
    for i, label in enumerate(SYNTHETIC_LABELS):
        for _ in range(n_per_class):
            rows.append((rng.choice(_TEMPLATES[label]).format(a=rng.choice(_ADJ[label])), i))
    rng.shuffle(rows)
    n = len(rows)
    a, b = int(n * 0.8), int(n * 0.9)

    def split(part):
        return Split([t for t, _ in part], [y for _, y in part])

    return Dataset(split(rows[:a]), split(rows[a:b]), split(rows[b:]), SYNTHETIC_LABELS, "synthetic", "lowercase")


def load(source: str, path: str | None = None) -> Dataset:
    if source == "mindbridge":
        return load_mindbridge(path or MINDBRIDGE_CSV)
    if source == "synthetic":
        return load_synthetic()
    raise ValueError(f"unknown data source: {source}")
