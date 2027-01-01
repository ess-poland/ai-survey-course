"""ESS missing-value codes, as in Lab M1L2.

ESS files mark missing answers with codes that depend on the number of digits of
the variable. The variable-by-variable dictionary `CODES` is built in Lab M1L2
from the codebook of the round named in the Data Annex.
"""
from __future__ import annotations

import pandas as pd

ESS_MISSING_CODES = {
    digits: {int(str(code) * digits): reason for code, reason in
             {6: "not_applicable", 7: "refusal", 8: "dont_know", 9: "no_answer"}.items()}
    for digits in (1, 2, 4)
}


def recode_missing(data: pd.DataFrame, codes: dict[str, dict[int, str]]) -> pd.DataFrame:
    """Return a copy in which missing-value codes are NaN and
    <variable>_miss records why each value is missing.

    `codes` maps each variable to its codes, for example
    ``{"trstprl": {77: "refusal", 88: "dont_know", 99: "no_answer"}}``.
    """
    out = data.copy()
    for var, mapping in codes.items():
        out[var + "_miss"] = out[var].map(mapping)
        out[var] = out[var].where(~out[var].isin(list(mapping)))
    return out
