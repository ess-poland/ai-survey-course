#!/usr/bin/env python3
"""Compute the table of country means by round used in Lab M1L5 when a participant has no multi-round file.

Input:  an ESS multi-round file (.sav) on the maintainer's computer; it never enters the repository.
Output: data/aggregates/trust_by_round.csv (one row per country and round; no respondent-level data).
Usage:  python scripts/make_aggregates.py data/raw/ess_multiround.sav
"""
import sys
from pathlib import Path

import numpy as np
import pyreadstat

ROOT = Path(__file__).resolve().parent.parent

df, _ = pyreadstat.read_sav(sys.argv[1], usecols=["cntry", "essround", "trstplt", "pspwght"])
df = df[df["trstplt"].between(0, 10) & df["pspwght"].notna()]
table = df.groupby(["cntry", "essround"])[["trstplt", "pspwght"]].apply(
    lambda g: np.average(g["trstplt"], weights=g["pspwght"])).round(3).rename("mean").reset_index()
table["n"] = df.groupby(["cntry", "essround"]).size().to_numpy()
table["essround"] = table["essround"].astype(int)
out = ROOT / "data" / "aggregates"
out.mkdir(exist_ok=True)
table.to_csv(out / "trust_by_round.csv", index=False)
print(f"{len(table)} rows, {table['cntry'].nunique()} countries, smallest n {table['n'].min()}")
