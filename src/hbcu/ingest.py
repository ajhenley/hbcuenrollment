"""Download and read IPEDS complete data files from NCES."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
BASE_URL = "https://nces.ed.gov/ipeds/datacenter/data/{name}.zip"

ADM_YEARS = range(2014, 2024)   # admissions component exists as its own file from 2014
EF_YEARS = range(2010, 2024)    # fall enrollment, longer history


def file_names() -> list[str]:
    names = [f"ADM{y}" for y in ADM_YEARS]
    names += [f"EF{y}A" for y in EF_YEARS]
    names += [f"HD{y}" for y in EF_YEARS]
    return names


def download_all(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in file_names():
        dest = RAW / f"{name}.zip"
        if dest.exists() and not force:
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(BASE_URL.format(name=name), dest)


def read_ipeds(name: str, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read one IPEDS file, preferring the NCES-revised (_rv) CSV when present."""
    with zipfile.ZipFile(RAW / f"{name}.zip") as z:
        csvs = [f for f in z.namelist() if f.lower().endswith(".csv")]
        revised = [f for f in csvs if "_rv" in f.lower()]
        member = (revised or csvs)[0]
        with z.open(member) as fh:
            df = pd.read_csv(fh, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.replace("﻿", "").str.replace("ï»¿", "").str.strip().str.upper()
    if usecols:
        df = df[[c for c in usecols if c in df.columns]]
    return df


if __name__ == "__main__":
    download_all()
