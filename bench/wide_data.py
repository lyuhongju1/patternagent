"""Wider, messier tables for the sharper necessity pilot (bench/NECESSITY_PLAN.md, pilot 3).

Selection rule, fixed before any agent run (2026-12-15):
- source: the OpenML catalog of active datasets with 40-120 features and 1,000-200,000 rows
  (API listing of that date), taken in order of dataset id;
- excluded before download: copies, subsamples or re-uploads of another listed dataset
  (kdd_*, uci_diabetes_p, *_seed_*_nrows_*, *_Copy, the 97/98 years of ipums_la), datasets of
  image or text features (Meta_Album_*), and all but the lowest id of a source family;
- processing, the same for every table: nominal columns whose values all parse as numbers
  become numeric; drop row labels (columns named id/*_id/*_nbr/url or
  text columns with more than half their values unique), constant columns and exact duplicate
  columns; keep at most 2000 rows (seed 1 subsample, as confirm_data);
- kept if, after processing, 40-120 columns remain, at least 1000 rows, and at least 10%
  missing cells or at least three categorical columns with more than 20 levels;
- the first 12 kept tables in id order are used. Only their shuffled controls are scored.
Raw files (the ARFF given by https://www.openml.org/api/v1/json/data/<id>, field url, saved
as realdata/raw/wide/oml_<id>.arff; too large for the repository) are fixed by their SHA-256
hashes (WIDE_SHA256)."""
from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "realdata" / "raw" / "wide"
N_MAX = 2000
CANDIDATES = (301, 372, 378, 4541, 41091, 42121, 42910, 43078, 43475, 43506, 43510, 43577,
              43615, 43733, 43764, 43799)
WIDE_SHA256: dict[str, str] = {
    "oml_372.arff": "843c1526c9d6b37ef5ebc03c6ad391a528ce6ae9c4562ec093a3228cd5d4763b",
    "oml_378.arff": "ef119e1fcb76604f596a45924c406db3f539a192d843c729f138ec9261928c5c",
    "oml_4541.arff": "0174efd57528ad19a289909e2eecb9079583106baad5d8e3b9a88af056870c05",
    "oml_42121.arff": "aaf6eb53fa4888238f0cb6ee41f4eda2615f3ae33adba8cd63cecb60b9e2bbce",
    "oml_42910.arff": "c53edd93a2a4620c4c0a4bd4c70a54f94c7a28c7e6bb59fc3ff20be24e3a3970",
    "oml_43078.arff": "1ea031bcee4b5baa9bfb2efaee5e16469e69428792350c77ce6ac789994d3dee",
    "oml_43506.arff": "f965381c72e22e922fda1f23e2518c0c1468b740f9cb75b6f8a5602428b284e1",
    "oml_43510.arff": "ac43a929bed3324e81d00988eb1052cf59e6cdfb4f96fa73b2cf3a73f9dc9a9e",
    "oml_43577.arff": "6905ce4049caae893a8874db1ebf4046b0ca2500c8439d89820614db6d7882e1",
    "oml_43615.arff": "fa0b0f8cb938fd72eff9eb73ee6abbb922d895b1577373eb15a3d148112a6d78",
    "oml_43733.arff": "623cb3f3179bf0c273afa8169936c5f36df9836761625b607a1d98011e1fe618",
    "oml_43764.arff": "38e33474f0376015cdd73856a9460bdfde88af6b443dd319fc344da50e05de46",
}


def _clean(c) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(c).strip()).strip("_")


def read_arff(p: Path) -> pd.DataFrame:
    names, types, data_at = [], [], None
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, ln in enumerate(lines):
        s = ln.strip()
        low = s.lower()
        if low.startswith("@attribute"):
            m = re.match(r"@attribute\s+('([^']*)'|\"([^\"]*)\"|(\S+))\s+(.*)$", s, re.I)
            names.append(m.group(2) or m.group(3) or m.group(4))
            types.append(m.group(5).strip())
        elif low.startswith("@data"):
            data_at = i + 1
            break
    body = "\n".join(l for l in lines[data_at:] if l.strip() and not l.startswith("%"))
    q = "'" if body.count("'") >= body.count('"') else '"'
    rows = list(csv.reader(io.StringIO(body), quotechar=q, skipinitialspace=True,
                           escapechar="\\"))
    df = pd.DataFrame([r[:len(names)] for r in rows], columns=names)
    df = df.replace({"?": np.nan, "": np.nan})
    for c, t in zip(names, types):
        if t.lower() in ("numeric", "real", "integer") or t.lower().startswith(("numeric", "real", "integer")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def process(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=_clean)
    df = df.loc[:, ~df.columns.duplicated()]
    for c in df.columns:  # nominal columns whose values are all numbers are numbers
        if not pd.api.types.is_numeric_dtype(df[c]):
            v = pd.to_numeric(df[c], errors="coerce")
            if v.notna().sum() == df[c].notna().sum() and v.notna().any():
                df[c] = v
    drop = []
    for c in df.columns:
        s = df[c]
        lc = c.lower()
        if lc in ("id", "url") or lc.endswith(("_id", "_nbr", "_url")) or lc.startswith("id_"):
            drop.append(c)
        elif s.nunique(dropna=True) <= 1:
            drop.append(c)
        elif not pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 0.5 * s.notna().sum():
            drop.append(c)
    df = df.drop(columns=drop)
    keep, seen = [], set()
    for c in df.columns:  # exact duplicate columns
        h = hashlib.sha256(pd.util.hash_pandas_object(df[c], index=False).values.tobytes()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep.append(c)
    df = df[keep]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("object")
    if len(df) > N_MAX:
        idx = np.sort(np.random.default_rng(1).choice(len(df), N_MAX, replace=False))
        df = df.iloc[idx]
    return df.reset_index(drop=True)


def criteria(df: pd.DataFrame, n_raw: int) -> dict:
    cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    big = [c for c in cats if df[c].nunique() > 20]
    miss = float(df.isna().to_numpy().mean())
    ok = 40 <= df.shape[1] <= 120 and n_raw >= 1000 and (miss >= 0.10 or len(big) >= 3)
    return {"cols": df.shape[1], "rows_raw": n_raw, "rows": len(df), "missing": round(miss, 3),
            "cats_over_20": len(big), "kept": ok}


def select(verbose: bool = True) -> list[int]:
    out = []
    for d in CANDIDATES:
        raw = read_arff(RAW / f"oml_{d}.arff")
        c = criteria(process(raw), len(raw))
        if verbose:
            print(d, c, flush=True)
        if c["kept"] and len(out) < 12:
            out.append(d)
    return out


NAMES_WIDE = ("oml_372", "oml_378", "oml_4541", "oml_42121", "oml_42910", "oml_43078", "oml_43506", "oml_43510", "oml_43577", "oml_43615", "oml_43733", "oml_43764")  # select() output, 2026-12-15


def load(name: str) -> pd.DataFrame:
    fname = f"{name}.arff"
    p = RAW / fname
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if WIDE_SHA256 and h != WIDE_SHA256[fname]:
        raise RuntimeError(f"{fname}: hash does not match the frozen hash")
    return process(read_arff(p))


def null_copy(df: pd.DataFrame, name: str) -> pd.DataFrame:
    rng = np.random.default_rng(int(hashlib.sha256(f"null|{name}".encode()).hexdigest()[:8], 16))
    return pd.DataFrame({c: df[c].to_numpy()[rng.permutation(len(df))] for c in df.columns})


if __name__ == "__main__":
    print(select())
