"""Real datasets (plan: bench/REAL_PLAN.md).

Six public tables, each with textbook findings (pairs of columns known to be dependent),
and a null control per table: every column permuted independently (fixed seed), which
destroys every link and any row order while keeping names and marginals. Raw files are in
bench/realdata/raw with SHA-256 hashes in REAL_PLAN.md; tables above 2000 rows are subsampled
with a fixed seed. Nothing here calls a model."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "realdata" / "raw"
N_MAX = 2000

SHA256 = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "diamonds.csv": "9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4",
    "geyser.csv": "ce8f6bd15967c9a3dee345aaf268f6b92623abb1e1d313e04d79b720aa6b8bd6",
    "mpg.csv": "c14b8b855ea7ee86cb9736bf8caaf281c4685ca08826f3eb2acaccaaf40f0d5a",
    "penguins.csv": "e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1",
    "winequality-red.csv": "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
}

# textbook findings: unordered column pairs known to be dependent (frozen in REAL_PLAN.md)
KNOWN = {
    "penguins": [("flipper_length_mm", "body_mass_g"), ("species", "flipper_length_mm"),
                 ("species", "bill_length_mm"), ("species", "island"), ("sex", "body_mass_g")],
    "mpg": [("mpg", "weight"), ("mpg", "displacement"), ("mpg", "horsepower"),
            ("cylinders", "displacement"), ("mpg", "model_year")],
    "geyser": [("duration", "waiting")],
    "diamonds": [("carat", "price"), ("carat", "x"), ("x", "y")],
    "wine": [("alcohol", "quality"), ("volatile_acidity", "quality"), ("fixed_acidity", "pH"),
             ("fixed_acidity", "density"), ("free_sulfur_dioxide", "total_sulfur_dioxide"),
             ("alcohol", "density")],
    "adult": [("income", "education"), ("income", "age"), ("income", "sex"),
              ("income", "hours_per_week"), ("relationship", "sex"),
              ("relationship", "marital_status")],
}
NAMES = list(KNOWN)

ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
              "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
              "hours_per_week", "native_country", "income"]


def _check(fname: str) -> Path:
    p = RAW / fname
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != SHA256[fname]:
        raise RuntimeError(f"{fname}: hash {h} does not match the frozen hash")
    return p


def _clean_names(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: str(c).strip().replace(" ", "_"))


def load(name: str) -> pd.DataFrame:
    if name == "penguins":
        df = pd.read_csv(_check("penguins.csv"))
    elif name == "mpg":
        df = pd.read_csv(_check("mpg.csv")).drop(columns=["name"])          # a unique label
    elif name == "geyser":
        df = pd.read_csv(_check("geyser.csv")).drop(columns=["kind"])       # a derived label
    elif name == "diamonds":
        df = pd.read_csv(_check("diamonds.csv"))
    elif name == "wine":
        df = pd.read_csv(_check("winequality-red.csv"), sep=";")
    elif name == "adult":
        df = pd.read_csv(_check("adult.data"), header=None, names=ADULT_COLS,
                         skipinitialspace=True, na_values="?")
        df = df.drop(columns=["education_num"])                          # a recoding of education
    else:
        raise KeyError(name)
    df = _clean_names(df)
    for c in df.columns:  # text columns as plain object strings
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("object")
    if len(df) > N_MAX:
        idx = np.sort(np.random.default_rng(1).choice(len(df), N_MAX, replace=False))
        df = df.iloc[idx]
    df = df.reset_index(drop=True)
    missing = {c for pair in KNOWN[name] for c in pair} - set(df.columns)
    if missing:
        raise RuntimeError(f"{name}: known-finding columns missing: {missing}")
    return df


def null_copy(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Every column permuted independently: all links and row order destroyed."""
    rng = np.random.default_rng(abs(hash_name(name)) % (2**32))
    return pd.DataFrame({c: df[c].to_numpy()[rng.permutation(len(df))] for c in df.columns})


def hash_name(name: str) -> int:
    return int(hashlib.sha256(f"null|{name}".encode()).hexdigest()[:8], 16)


# ---- scoring ---------------------------------------------------------------------------

ROW = "__row__"


def sides(spec: dict):
    """The two column sets a confirmed test asserts are dependent, read from its null:
    dependence test -> (x, {y}); compression test -> (transform columns not shuffled,
    shuffled columns). None for row-order tests and tests whose null shuffles everything."""
    if spec.get("type") == "dependence":
        x = set(spec["x"])
        if x == {ROW}:
            return None
        return frozenset(x), frozenset([spec["y"]])
    nl = spec["null"]
    p = nl.get("params", {})
    shuffled = set(p.get("cols") or ([p["col"]] if "col" in p else []))
    if not shuffled:
        return None
    used = set()
    for st in spec["transform"]["steps"]:
        for k in ("by", "on", "keep", "cols"):
            v = st.get("params", {}).get(k)
            if v:
                used |= set(v if isinstance(v, list) else [v])
    other = used - shuffled
    if not other:
        return None
    return frozenset(other), frozenset(shuffled)


def rediscovered(name: str, confirmed_specs: list[dict]) -> list[tuple[str, str]]:
    """Known findings (a, b) with a confirmed test that puts a on one side and b on the
    other."""
    hits = []
    for a, b in KNOWN[name]:
        for spec in confirmed_specs:
            s = sides(spec)
            if s and ((a in s[0] and b in s[1]) or (b in s[0] and a in s[1])):
                hits.append((a, b))
                break
    return hits
