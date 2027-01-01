"""The synthetic file keeps the ESS structure that the notebooks rely on."""
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ["idno", "cntry", "essround", "dweight", "pspwght", "pweight", "anweight", "stratum", "psu",
            "gndr", "agea", "eduyrs", "eisced", "polintr", "vote", "imsmetn",
            "trstprl", "trstlgl", "trstplt", "stfdem", "ppltrst", "imbgeco"]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "synthetic" / "ess_synthetic.csv")


def test_columns(df):
    assert set(REQUIRED) <= set(df.columns)


def test_missing_codes_present(df):
    assert df["trstprl"].isin([77, 88, 99]).any()
    assert df["polintr"].isin([7, 8, 9]).any()


def test_pweight_constant_within_country_round(df):
    assert (df.groupby(["cntry", "essround"])["pweight"].nunique() == 1).all()


def test_anweight_is_product(df):
    assert ((df["anweight"] - df["pspwght"] * df["pweight"]).abs() < 1e-5).all()


def test_several_psus_per_stratum(df):
    assert (df.groupby(["cntry", "essround", "stratum"])["psu"].nunique() >= 2).all()


def test_data_files_in_git():
    """The synthetic file is in the repository, and no other data file is (CLAUDE.md O4)."""
    r = subprocess.run(["git", "ls-files", "data", "*.sav", "*.dta", "*.por", "*.parquet"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    files = {f for f in r.stdout.splitlines() if not f.endswith("README.md")}
    assert "data/synthetic/ess_synthetic.csv" in files
    allowed = ("data/synthetic/ess_synthetic.csv", "data/demo/", "data/fit-tables/", "data/path-c/",
               "data/aggregates/trust_by_round.csv")   # means by country and round, checked below
    assert not [f for f in files if not f.startswith(allowed)]


def test_aggregates_hold_no_respondents():
    df = pd.read_csv(ROOT / "data" / "aggregates" / "trust_by_round.csv")
    assert list(df.columns) == ["cntry", "essround", "mean", "n"]
    assert not df.duplicated(["cntry", "essround"]).any() and df["n"].min() >= 100
