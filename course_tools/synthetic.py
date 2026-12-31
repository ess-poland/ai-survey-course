"""Synthetic data in SPSS format, so that notebooks can read them like an ESS file.

The repository stores the synthetic data as CSV only: SPSS files are blocked by
.gitignore, which keeps ESS microdata out of the repository.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REASONS = {6: "Not applicable", 7: "Refusal", 8: "Don't know", 9: "No answer"}
TRUST = ("trstprl", "trstlgl", "trstplt", "stfdem", "ppltrst", "imbgeco")
VALUES = {
    "vote": {1: "Yes", 2: "No", 3: "Not eligible to vote"},
    "gndr": {1: "Male", 2: "Female"},
    "eisced": {55: "Other"},
    **{v: {0: "Lowest", 10: "Highest"} for v in TRUST},
}
LABELS = {"trstprl": "Trust in country's parliament (synthetic data)", "vote": "Voted last national election (synthetic data)"}


def _missing_codes(var: str) -> dict[int, str]:
    """Missing-value codes present in the synthetic file, by field width."""
    if var == "gndr":
        return {9: "No answer"}
    if var == "agea":
        return {999: "Not available"}
    if var in TRUST or var in ("eduyrs", "eisced", "hinctnta"):
        return {k * 11: r for k, r in REASONS.items() if k > 6}
    if var in ("domicil", "polintr", "health", "vote", "imsmetn"):
        return {k: r for k, r in REASONS.items() if k > 6}
    return {}


def _read(owner: str, repo: str, release: str) -> pd.DataFrame:
    local = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "ess_synthetic.csv"
    return pd.read_csv(local if local.exists() else (
        f"https://raw.githubusercontent.com/{owner}/{repo}/{release}/data/synthetic/ess_synthetic.csv"))


def write_synthetic_step1(path: Path, owner: str = "", repo: str = "", release: str = "main") -> None:
    """Write the synthetic counterpart of the file that Lab M1L2 saves."""
    df = _read(owner, repo, release)
    for var in list(df.columns):
        if codes := _missing_codes(var):
            reasons = {k: r.lower().replace("'", "").replace(" ", "_") for k, r in codes.items()}
            df[var + "_miss"] = df[var].map(reasons)
            df[var] = df[var].astype(float).mask(df[var].isin(list(codes)))
    df.to_parquet(path)


def write_synthetic_sav(path: Path, owner: str = "", repo: str = "", release: str = "main") -> None:
    """Write the synthetic file with ESS-like labels and declared missing values to `path`."""
    import pyreadstat

    df = _read(owner, repo, release)
    df.insert(0, "name", "synthetic")
    df.insert(1, "edition", "synthetic")
    codes = {v: c for v in df.columns if (c := _missing_codes(v))}
    pyreadstat.write_sav(
        df, str(path),
        column_labels=[LABELS.get(v, f"{v} (synthetic data)") for v in df.columns],
        variable_value_labels={v: {**VALUES.get(v, {}), **c} for v, c in codes.items()},
        # SPSS accepts at most three single codes; ESS items with four codes declare a range.
        missing_ranges={v: [{"lo": min(c), "hi": max(c)}] if v == "health" else list(c) for v, c in codes.items()},
    )
