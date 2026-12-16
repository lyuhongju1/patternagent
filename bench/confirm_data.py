"""Tables for the confirmatory study (plan: bench/CONFIRM_PLAN.md, frozen at tag confirm-v1).

Twenty-two public tables not used in development. Each known relationship is an unordered
column pair taken from a source outside this project (the dataset's documentation, the paper
that introduced it, or a textbook that analyses it); the source and its location are stored
with the pair in KNOWN. Pairs that hold by construction are in DEFINITIONAL and are scored as
a secondary outcome only. Pairs a source documents as unrelated are in DOCUMENTED_NULL.

Processing rules, applied the same way to every table and fixed before any run:
- drop row labels (ids, names, dates, free text) and constant columns;
- drop columns that are an exact copy or recoding of another column, or whose sum is
  another column, keeping the column named in the known relationships;
- apply a row filter only where the cited source states one (mariokart, total_pr < 100);
- at least 100 rows, so the 30% held-out part holds the 20 complete rows a test needs
  (LifeCycleSavings, 50 rows, was dropped by this rule);
- clean names to ASCII with underscores; at most 2000 rows (seed 1 subsample, as real-v1).

hidden(): the same table with column names replaced by c01, c02, ... in a seeded random
order and text labels within each column replaced by L1, L2, ... (sorted original order), so
neither names nor labels reveal the dataset. Values and row order are unchanged. Nothing
here calls a model."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "realdata" / "raw" / "confirm"
N_MAX = 2000

SHA256 = {
    "abalone.data": "de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f",
    "Advertising.csv": "5d88819733db0d929716e9c8fa87f20fe1ec12a9ba2feb43ed7e69e585ace3ad",
    "agaricus-lepiota.data": "e65d082030501a3ebcbcd7c9f7c71aa9d28fdfff463bf4cf4716a3fe13ac360e",
    "airquality.csv": "65d2c4afd976c169af9bb0bd97e9e78e1e8a185f1b52e2e3153e30f90c7fb5f8",
    "bank-full.csv": "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d",
    "bike-day.csv": "a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be",
    "Carseats.csv": "c5f5f08e2837f7df76caaf0f71e90c018ede45215e7826a609c6578b47cd5464",
    "county.csv": "e2597e71514df2215b87722fcdaafad65b51edcdaf7abd81462350de1b9723f1",
    "Credit.csv": "23b9609ae74ff59a7d48be6b0173bb8e16785e95b49f8d54cea37fe2db64dff4",
    "Default.csv": "032b79d6f3de539777af8d211c8113c0087fb0e2cf2984bb9deba27573e3203d",
    "earnings.csv": "53c39ea641452a52df365969035d844559236c34f09b6c2b0394d7cbea64ee4d",
    "german.data": "b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871",
    "Hitters.csv": "fbbe109f430a9983858135405d0a0914758f1fa1eac6aec8b048ac3b1d12b019",
    "housing.csv": "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
    "iris.data": "6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0",
    "kidiq.csv": "98d03585ae6fe802bc8de6a3dde42f5a93eb3ba8cf6fdd134d1d72ae4d2c79c8",
    "mariokart.csv": "add6d71317c4da47991c99044e26012bb91a759b20a2d7b3df77e2f5c2ddd427",
    "SeoulBikeData.csv": "373339b71a8935d69e9af0abf26a70744632119862eeb3919efb389a7b749c60",
    "student-mat.csv": "e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80",
    "titanic.csv": "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2",
    "Wage.csv": "f4856202eeb7b716ee2929c11051a06a58982ca51141055104b004d59c93c326",
    "wdbc.data": "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a",
}

UCI = "https://archive.ics.uci.edu"
ISLR = "James, Witten, Hastie, Tibshirani, An Introduction to Statistical Learning, 1st ed., 7th printing (statlearning.com/s/ISLR-Seventh-Printing.pdf)"
IMS = "Cetinkaya-Rundel and Hardin, Introduction to Modern Statistics, 2nd ed. (openintro-ims.netlify.app)"
ROS = "Gelman, Hill, Vehtari, Regression and Other Stories (users.aalto.fi/~ave/ROS.pdf)"

# table -> list of (a, b, source and location)
KNOWN = {
    "abalone": [(a, "rings", f"{UCI} abalone.names, attribute correlations with rings ({c})")
                for a, c in [("shell_weight", "0.628"), ("diameter", "0.575"), ("height", "0.557"),
                             ("length", "0.557"), ("whole_weight", "0.540")]],
    "student": [("G3", "G2", f"{UCI} dataset 320 page (G3 has a strong correlation with G2 and G1)"),
                ("G3", "G1", f"{UCI} dataset 320 page (same sentence)"),
                ("G3", "failures", "Cortez and Silva 2008, Using data mining to predict secondary school student performance, p. 6"),
                ("G3", "absences", "Cortez and Silva 2008, Table 6 (input relevance)"),
                ("G3", "goout", "Cortez and Silva 2008, p. 6 (decision rules)")],
    "mushroom": [("class", a, f"{UCI} agaricus-lepiota.names, disjunctive rules {r}")
                 for a, r in [("odor", "P_1"), ("spore_print_color", "P_2"),
                              ("stalk_surface_below_ring", "P_3"), ("habitat", "P_4"),
                              ("cap_color", "P_4")]],
    "german": [("credit_risk", a, "Groemping 2019, South German Credit Data, Beuth report 4/2019, Table 1")
               for a in ("status", "credit_history", "savings")],
    "bike": [("cnt", a, f"{UCI} dataset 275 Readme.txt (weather conditions, season, day of week can affect rental behaviour)")
             for a in ("season", "weathersit", "weekday")],
    "iris": [("species", a, f"{UCI} iris.names, class correlation {c}")
             for a, c in [("petal_length", "0.9490"), ("petal_width", "0.9565"), ("sepal_length", "0.7826")]],
    "titanic": [("survived", "sex", "Dawson 1995, The unusual episode data set, J. Statistics Education 3(3), para. 3 and 19"),
                ("survived", "pclass", "Dawson 1995, para. 3 and 19"),
                ("survived", "age", "Dawson 1995, para. 19 (children)")],
    "airquality": [("Ozone", "Wind", "Bruntz, Cleveland, Kleiner, Warner 1974, Science 186, abstract"),
                   ("Ozone", "Solar_R", "Bruntz et al. 1974, abstract")],
    "wdbc": [("diagnosis", a, f"{UCI} wdbc.names; Street, Wolberg, Mangasarian 1993 (separating plane on worst area, worst smoothness, mean texture)")
             for a in ("area_worst", "smoothness_worst", "texture_mean")],
    "bank": [("y", "duration", f"{UCI} dataset 222 bank-additional-names.txt (duration highly affects the output target)"),
             ("y", "month", "Moro, Laureano, Cortez 2011, Using data mining for bank direct marketing")],
    "seoul": [("Rented_Bike_Count", "Temperature_C", f"{UCI} dataset 560; Sathishkumar, Park, Cho 2020 abstract"),
              ("Rented_Bike_Count", "Hour", "Sathishkumar et al. 2020 abstract")],
    "california": [("median_house_value", "median_income", "Pace and Barry 1997, StatLib cadata.txt regression table (t = 45.8)"),
                   ("median_house_value", "housing_median_age", "Pace and Barry 1997, same table (t = 33.6)")],
    "advertising": [("TV", "sales", f"{ISLR}, p. 63"), ("radio", "sales", f"{ISLR}, p. 71"),
                    ("newspaper", "sales", f"{ISLR}, p. 71 (simple regression)"),
                    ("radio", "newspaper", f"{ISLR}, p. 74 (correlation 0.35)")],
    "credit": [("Income", "Balance", f"{ISLR}, p. 90"), ("Limit", "Balance", f"{ISLR}, p. 219"),
               ("Rating", "Balance", f"{ISLR}, p. 219"), ("Student", "Balance", f"{ISLR}, p. 219")],
    "wage": [("wage", a, f"{ISLR}, p. 2 (Figure 1.1)") for a in ("age", "year", "education")],
    "hitters": [("Salary", "Years", f"{ISLR}, p. 305"), ("Salary", "Hits", f"{ISLR}, pp. 305-306"),
                ("Salary", "CRBI", f"{ISLR}, p. 247")],
    "carseats": [("Sales", "ShelveLoc", f"{ISLR}, p. 119"), ("Sales", "Price", f"{ISLR}, p. 118 (table)"),
                 ("Sales", "CompPrice", f"{ISLR}, p. 118 (table)"), ("Sales", "Age", f"{ISLR}, p. 118 (table)")],
    "default": [("default", "balance", f"{ISLR}, p. 136"), ("default", "student", f"{ISLR}, p. 136"),
                ("student", "balance", f"{ISLR}, p. 136")],
    "county": [("homeownership", "multi_unit", f"{IMS}, section 1.2"),
               ("pop_change", "median_hh_income", f"{IMS}, section 1.2"),
               ("poverty", "unemployment_rate", f"{IMS}, section 5.8")],
    "mariokart": [("total_pr", "cond", f"{IMS}, chapter 27.1"), ("wheels", "cond", f"{IMS}, chapter 27.1"),
                  ("total_pr", "wheels", f"{IMS}, chapter 27.1")],
    "kidiq": [("kid_score", "mom_hs", f"{ROS}, p. 131"), ("kid_score", "mom_iq", f"{ROS}, p. 132"),
              ("kid_score", "mom_work", f"{ROS}, section 12.5")],
    "earnings": [("earn", "height", f"{ROS}, section 6.3"), ("earn", "male", f"{ROS}, section 6.3"),
                 ("height", "weight", f"{ROS}, section 9.2")],
}
NAMES = list(KNOWN)

# pairs that hold by construction or near-identity (secondary outcome only)
DEFINITIONAL = {
    "abalone": [("length", "diameter"), ("whole_weight", "shucked_weight")],
    "bike": [("temp", "atemp")],
    "iris": [("petal_length", "petal_width")],
    "wdbc": [("radius_mean", "perimeter_mean"), ("radius_mean", "area_mean")],
    "california": [("total_rooms", "total_bedrooms"), ("households", "population")],
    "credit": [("Limit", "Rating")],
    "county": [("pop_change", "pop2010"), ("pop_change", "pop2017"), ("pop2010", "pop2017")],
    "hitters": [("CHits", "CAtBat"), ("Hits", "AtBat")],
}

# pairs a source documents as unrelated (descriptive secondary outcome only)
DOCUMENTED_NULL = {
    "carseats": [("Sales", "Population", f"{ISLR}, p. 118")],
    "credit": [("Limit", "Age", f"{ISLR}, p. 99")],
    "mariokart": [("total_pr", "duration", f"{IMS}, Table 27.4")],
}

ABALONE = ["sex", "length", "diameter", "height", "whole_weight", "shucked_weight",
           "viscera_weight", "shell_weight", "rings"]
MUSHROOM = ["class", "cap_shape", "cap_surface", "cap_color", "bruises", "odor",
            "gill_attachment", "gill_spacing", "gill_size", "gill_color", "stalk_shape",
            "stalk_root", "stalk_surface_above_ring", "stalk_surface_below_ring",
            "stalk_color_above_ring", "stalk_color_below_ring", "veil_type", "veil_color",
            "ring_number", "ring_type", "spore_print_color", "population", "habitat"]
GERMAN = ["status", "duration", "credit_history", "purpose", "amount", "savings",
          "employment_duration", "installment_rate", "personal_status_sex", "other_debtors",
          "present_residence", "property", "age", "other_installment_plans", "housing",
          "number_credits", "job", "people_liable", "telephone", "foreign_worker", "credit_risk"]
WDBC_F = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
          "concave_points", "symmetry", "fractal_dimension"]
WDBC = ["id", "diagnosis"] + [f"{f}_{s}" for s in ("mean", "se", "worst") for f in WDBC_F]
IRIS = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
SEOUL = ["Date", "Rented_Bike_Count", "Hour", "Temperature_C", "Humidity_pct", "Wind_speed_ms",
         "Visibility_10m", "Dew_point_temperature_C", "Solar_Radiation_MJm2", "Rainfall_mm",
         "Snowfall_cm", "Seasons", "Holiday", "Functioning_Day"]


def _check(fname: str) -> Path:
    p = RAW / fname
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != SHA256[fname]:
        raise RuntimeError(f"{fname}: hash {h} does not match the frozen hash")
    return p


def _clean(c) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(c).strip()).strip("_")


def _raw(name: str) -> pd.DataFrame:
    R = pd.read_csv
    if name == "abalone":
        return R(_check("abalone.data"), header=None, names=ABALONE)
    if name == "student":
        return R(_check("student-mat.csv"), sep=";")
    if name == "mushroom":
        return R(_check("agaricus-lepiota.data"), header=None, names=MUSHROOM,
                 na_values="?").drop(columns=["veil_type"])                  # constant
    if name == "german":
        return R(_check("german.data"), header=None, names=GERMAN, sep=" ")
    if name == "bike":
        return R(_check("bike-day.csv")).drop(columns=["instant", "dteday",  # row labels
                                                       "casual", "registered"])  # sum to cnt
    if name == "iris":
        return R(_check("iris.data"), header=None, names=IRIS)
    if name == "titanic":  # copies or recodings of other columns
        return R(_check("titanic.csv")).drop(columns=["alive", "class", "embark_town", "who",
                                                      "adult_male", "alone"])
    if name == "airquality":
        return R(_check("airquality.csv")).drop(columns=["rownames"])
    if name == "wdbc":
        return R(_check("wdbc.data"), header=None, names=WDBC).drop(columns=["id"])
    if name == "bank":
        return R(_check("bank-full.csv"), sep=";")
    if name == "seoul":
        return R(_check("SeoulBikeData.csv"), encoding="latin-1", header=0,
                 names=SEOUL).drop(columns=["Date"])
    if name == "california":
        return R(_check("housing.csv"))
    if name == "advertising":
        return R(_check("Advertising.csv")).drop(columns=["Unnamed: 0"])
    if name == "credit":
        return R(_check("Credit.csv"))
    if name == "wage":  # region has one level; logwage is a recoding of wage
        return R(_check("Wage.csv")).drop(columns=["rownames", "region", "logwage"])
    if name == "hitters":
        return R(_check("Hitters.csv")).drop(columns=["rownames"])
    if name == "carseats":
        return R(_check("Carseats.csv")).drop(columns=["rownames"])
    if name == "default":
        return R(_check("Default.csv")).drop(columns=["rownames"])
    if name == "county":
        return R(_check("county.csv")).drop(columns=["name"])
    if name == "mariokart":  # the source analyses total_pr < 100
        d = R(_check("mariokart.csv"))
        return d[d.total_pr < 100].drop(columns=["id", "title"])
    if name == "kidiq":
        return R(_check("kidiq.csv"))
    if name == "earnings":
        return R(_check("earnings.csv")).drop(columns=["earnk"])            # earn / 1000
    raise KeyError(name)


def load(name: str) -> pd.DataFrame:
    df = _raw(name).rename(columns=_clean)
    for c in df.columns:  # text columns as plain object strings
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype("object")
    if len(df) > N_MAX:
        idx = np.sort(np.random.default_rng(1).choice(len(df), N_MAX, replace=False))
        df = df.iloc[idx]
    df = df.reset_index(drop=True)
    need = {c for a, b, *_ in KNOWN[name] for c in (a, b)}
    need |= {c for a, b, *_ in DEFINITIONAL.get(name, []) + DOCUMENTED_NULL.get(name, []) for c in (a, b)}
    missing = need - set(df.columns)
    if missing:
        raise RuntimeError(f"{name}: listed columns missing: {missing}")
    return df


def null_copy(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Every column permuted independently: all links and row order destroyed."""
    rng = np.random.default_rng(_h(f"null|{name}"))
    return pd.DataFrame({c: df[c].to_numpy()[rng.permutation(len(df))] for c in df.columns})


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def hidden_map(df: pd.DataFrame, name: str) -> dict:
    """Original column -> c01, c02, ... in a seeded random order."""
    order = np.random.default_rng(_h(f"hidden|{name}")).permutation(len(df.columns))
    w = max(2, len(str(len(df.columns))))
    return {df.columns[j]: f"c{i + 1:0{w}d}" for i, j in enumerate(order)}


def hidden(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Names replaced by the hidden map (columns listed in c01 order); text labels in each
    column replaced by L1, L2, ... by sorted original label. Missing values stay missing."""
    m = hidden_map(df, name)
    out = {}
    for c in sorted(df.columns, key=lambda c: m[c]):
        s = df[c]
        if s.dtype == object:
            levels = sorted({str(v) for v in s.dropna()})
            code = {v: f"L{i + 1}" for i, v in enumerate(levels)}
            s = s.map(lambda v: code[str(v)] if pd.notna(v) else v).astype("object")
        out[m[c]] = s.to_numpy()
    return pd.DataFrame(out)


def known_pairs(name: str, which: str = "known", hide: bool = False, df=None) -> list[tuple[str, str]]:
    src = {"known": KNOWN, "definitional": DEFINITIONAL, "null": DOCUMENTED_NULL}[which]
    pairs = [(a, b) for a, b, *_ in src.get(name, [])]
    if hide:
        m = hidden_map(df if df is not None else load(name), name)
        pairs = [(m[a], m[b]) for a, b in pairs]
    return pairs
