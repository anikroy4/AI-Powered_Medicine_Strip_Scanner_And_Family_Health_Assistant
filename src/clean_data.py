"""
Dataset Cleaning — AI Medicine Strip Scanner & Family Health Assistant
=====================================================================
Owner : Md Wasee Uddin (0112320066) — Member 2, KNN Matching & Dataset Lead
Lab   : Week 1 / Lab 8 (Data & Image Cleaning)

Loads the open "Assorted Medicine Dataset of Bangladesh" (MedEx scrape,
medicine.csv + generic.csv), cleans it with Pandas and writes one tidy table:

    data/processed/medicines_clean.csv

Columns: brand, generic, strength, dosage_form, manufacturer, type,
         drug_class, uses, side_effects, warnings, match_key

Cleaning rules
--------------
 1. Strip HTML tags / entities and collapse whitespace in every text column.
 2. Drop rows with a missing brand or generic name.
 3. Normalise casing (Title Case for names) and trim stray punctuation.
 4. Join each brand to its generic monograph (uses, side effects, warnings).
 5. Deduplicate on (brand, generic, strength, dosage_form), keeping the row
    that has the most filled-in information.
 6. Build `match_key` (lower-case "brand generic strength") used by the
    KNN / TF-IDF matcher on OCR text.
 7. Validate the output (no nulls in key columns, no duplicates).

Usage
-----
    python src/clean_data.py            # download (if needed) + clean + validate
    python src/clean_data.py --no-download
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_CSV = PROCESSED_DIR / "medicines_clean.csv"

DATASET_BASE_URL = (
    "https://huggingface.co/datasets/jason1966/"
    "ahmedshahriarsakib_assorted-medicine-dataset-of-bangladesh/resolve/main"
)
RAW_FILES = ("medicine.csv", "generic.csv")

KEY_COLS = ["brand", "generic", "strength", "dosage_form"]
OUT_COLS = [
    "brand", "generic", "strength", "dosage_form", "manufacturer", "type",
    "drug_class", "uses", "side_effects", "warnings", "match_key",
]
MAX_TEXT_LEN = 500  # keep facts short & readable in the app

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Step 0: download
# --------------------------------------------------------------------------- #
def download_raw(force: bool = False) -> None:
    """Download the raw CSVs into data/raw/ if they are not there yet."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        dest = RAW_DIR / name
        if dest.exists() and not force:
            continue
        url = f"{DATASET_BASE_URL}/{name}"
        print(f"[download] {url}")
        urllib.request.urlretrieve(url, dest)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def clean_text(value) -> str:
    """Remove HTML, decode entities, collapse whitespace."""
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip(" ,;.-\u00a0")
    return text


def shorten(text: str, limit: int = MAX_TEXT_LEN) -> str:
    """Cut long monograph text at a sentence boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    dot = cut.rfind(". ")
    return (cut[: dot + 1] if dot > limit * 0.5 else cut.rstrip()) + " ..."


def normalise_name(text: str) -> str:
    text = clean_text(text)
    return " ".join(w if w.isupper() and len(w) <= 4 else w.capitalize()
                    for w in text.split())


def make_match_key(row: pd.Series) -> str:
    parts = [row["brand"], row["generic"], row["strength"]]
    key = " ".join(p for p in parts if p).lower()
    key = re.sub(r"[^a-z0-9%/.+ ]", " ", key)
    return _WS_RE.sub(" ", key).strip()


# --------------------------------------------------------------------------- #
# Load + clean
# --------------------------------------------------------------------------- #
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    med = pd.read_csv(RAW_DIR / "medicine.csv", dtype=str)
    gen = pd.read_csv(RAW_DIR / "generic.csv", dtype=str)
    med.columns = [c.strip().lower() for c in med.columns]
    gen.columns = [c.strip().lower() for c in gen.columns]
    return med, gen


def clean_generics(gen: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame({
        "generic": gen["generic name"].map(normalise_name),
        "drug_class": gen["drug class"].map(clean_text),
        "uses": gen["indication description"].map(clean_text),
        "uses_short": gen["indication"].map(clean_text),
        "side_effects": gen["side effects description"].map(clean_text),
        "warnings": (
            gen["contraindications description"].map(clean_text) + " "
            + gen["precautions description"].map(clean_text)
        ).str.strip(),
    })
    g["uses"] = g["uses"].where(g["uses"] != "", g["uses_short"])
    g = g.drop(columns="uses_short")
    for c in ("uses", "side_effects", "warnings"):
        g[c] = g[c].map(shorten)
    g["_filled"] = (g[["drug_class", "uses", "side_effects", "warnings"]] != "").sum(axis=1)
    g = (g[g["generic"] != ""]
         .sort_values("_filled", ascending=False)
         .drop_duplicates("generic")
         .drop(columns="_filled"))
    g["_gkey"] = g["generic"].str.lower()
    return g


def clean_medicines(med: pd.DataFrame) -> pd.DataFrame:
    m = pd.DataFrame({
        "brand": med["brand name"].map(normalise_name),
        "generic": med["generic"].map(normalise_name),
        "strength": med["strength"].map(clean_text),
        "dosage_form": med["dosage form"].map(clean_text),
        "manufacturer": med["manufacturer"].map(clean_text),
        "type": med["type"].map(clean_text).str.lower(),
    })
    m = m[(m["brand"] != "") & (m["generic"] != "")]
    m["_gkey"] = m["generic"].str.lower()
    return m


def build_clean_table(med: pd.DataFrame, gen: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {"raw_medicine_rows": len(med), "raw_generic_rows": len(gen)}
    m = clean_medicines(med)
    stats["after_drop_missing"] = len(m)
    g = clean_generics(gen)

    df = m.merge(g.drop(columns="generic"), on="_gkey", how="left").drop(columns="_gkey")
    df = df.fillna("")

    info_cols = ["manufacturer", "drug_class", "uses", "side_effects", "warnings"]
    df["_filled"] = (df[info_cols] != "").sum(axis=1)
    dedup_key = df[KEY_COLS].apply(lambda s: s.str.lower())
    df = df.assign(**{f"_k{i}": dedup_key[c] for i, c in enumerate(KEY_COLS)})
    kcols = [f"_k{i}" for i in range(len(KEY_COLS))]
    before = len(df)
    df = (df.sort_values("_filled", ascending=False)
            .drop_duplicates(kcols)
            .drop(columns=kcols + ["_filled"]))
    stats["duplicates_removed"] = before - len(df)

    df["match_key"] = df.apply(make_match_key, axis=1)
    df = df[OUT_COLS].sort_values(["brand", "strength"]).reset_index(drop=True)
    stats["clean_rows"] = len(df)
    stats["with_uses"] = int((df["uses"] != "").sum())
    stats["unique_generics"] = df["generic"].nunique()
    return df, stats


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(df: pd.DataFrame) -> list[str]:
    problems = []
    for c in ("brand", "generic", "match_key"):
        n = int((df[c].isna() | (df[c] == "")).sum())
        if n:
            problems.append(f"{n} empty values in '{c}'")
    dups = int(df.duplicated(subset=[c for c in KEY_COLS]).sum())
    if dups:
        problems.append(f"{dups} duplicate rows on {KEY_COLS}")
    if df["uses"].str.contains("<", regex=False).any():
        problems.append("HTML left in 'uses'")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    if not args.no_download:
        download_raw()
    med, gen = load_raw()
    df, stats = build_clean_table(med, gen)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    print("\n=== Cleaning report ===")
    for k, v in stats.items():
        print(f"{k:>22}: {v}")
    print(f"{'output':>22}: {OUT_CSV.relative_to(ROOT)}")

    problems = validate(df)
    if problems:
        print("\nVALIDATION FAILED:\n - " + "\n - ".join(problems))
        return 1
    print("\nValidation passed ✔")
    print(df[["brand", "generic", "strength", "dosage_form"]].head(10).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
