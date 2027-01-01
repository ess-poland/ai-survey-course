"""Catch-up notebook for Modules 1 and 2: rebuilds the files saved in Labs M1L2 and M1L4.

One version only, without gaps. tests/test_notebooks.py checks that the result equals that of the labs.
"""
# %% [markdown] title
# # Catch-up — The Files from Labs M1L2 and M1L4
#
# This notebook rebuilds two files from your own ESS download:
#
# | File | Made in | Needed in |
# |---|---|---|
# | `ess_clean_step1.parquet` | Lab M1L2 | Labs M1L3 and M1L4 |
# | `ess_clean.parquet` | Lab M1L4 | Labs M1L5 and M1L6, labs of Module 2 |
#
# **Who needs it?** You skipped Lab M1L2 or M1L4, you start the course in Module 2, or you work in Binder, where files disappear when a session ends. If you have both files already, you do not need this notebook.
#
# **Estimated time:** 10 minutes, after you have downloaded the ESS file. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **How to work.** There is nothing to fill in. Do two things:
#
# 1. Download the ESS file named in the Data Annex, in the `.sav` format (listed as SPSS). Name it `ess_integrated.sav` and put it in the folder `data/raw` of your project. The setup cell below creates this folder and prints where it is. In Colab, open the folder in Google Drive and upload the file there. In Binder, upload the file in every session.
# 2. Run the cells from top to bottom: click a cell and press Shift+Enter.
#
# The notebook prepares the data, but it does not teach you how. Lessons 1.2 and 1.4 explain the decisions behind each step.

# %% course-config

# %% [markdown]
# ## Setup
#
# The first cell prepares storage and paths. The second records library versions. The third checks that the ESS file is in place.

# %% include setup

# %% include versions

# %% include data

# %% [markdown] overwrite
# **Your existing files.** This notebook would replace both files if you already have them. Variables that you added yourself would be lost. The next cell therefore stops if it finds one of the files. If you do want to replace them, change `False` to `True` in the first line and run the cell again.

# %% overwrite
OVERWRITE = False

STEP1, STEP2 = CLEAN / 'ess_clean_step1.parquet', CLEAN / 'ess_clean.parquet'
existing = [f.name for f in (STEP1, STEP2) if f.exists()]
if existing and not OVERWRITE:
    raise FileExistsError(f'You already have {existing} in {CLEAN}. To replace, write OVERWRITE = True '
                          'in the first line of this cell and run it again.')
print('Files to be replaced:', existing or 'none')

# %% [markdown] step-1
# ## Step 1. Read the ESS file
#
# The complete file has several hundred variables. The course uses 39 of them, listed below by the number of digits in their codes. `user_missing=True` keeps codes such as 77 ("refusal") in the data, so that Step 2 can record the reason for every missing answer.

# %% step-1
import numpy as np
import pandas as pd
import pyreadstat

ID_DESIGN = ['name', 'essround', 'edition', 'idno', 'cntry',
             'dweight', 'pspwght', 'pweight', 'anweight', 'stratum', 'psu']
ONE_DIGIT = ['polintr', 'imsmetn', 'imdfetn', 'impcntr', 'wrclmch', 'domicil', 'health', 'sclact']
TWO_DIGIT = ['trstprl', 'trstlgl', 'trstplc', 'trstplt', 'trstprt', 'stfdem', 'ppltrst', 'pplfair',
             'pplhlp', 'imbgeco', 'imueclt', 'imwbcnt', 'sclmeet', 'hinctnta', 'eisced', 'eduyrs']
OTHER = ['gndr', 'vote', 'agea', 'yrbrn']

_, meta_all = pyreadstat.read_sav(ESS_FILE, metadataonly=True)
wanted = ID_DESIGN + ONE_DIGIT + TWO_DIGIT + OTHER
columns = [v for v in wanted if v in meta_all.column_names]
print('Not in your file:', [v for v in wanted if v not in columns] or 'none')

df, meta = pyreadstat.read_sav(ESS_FILE, usecols=columns, user_missing=True)
print('Respondents and variables loaded:', df.shape)
print('Edition:', df['edition'].unique())

# %% [markdown] step-1
# Every variable should be in the file. If the list after "Not in your file" is not empty, you probably downloaded another file than the one named in the Data Annex.

# %% [markdown] step-2
# ## Step 2. Missing answers (Lab M1L2)
#
# Codes such as 77, 88 and 99 are not answers. The cell replaces them with empty values (`NaN`) and records the reason in a new column that ends in `_miss`. For example, `trstprl_miss` says "refusal" or "dont_know". Code 3 on `vote`, "not eligible to vote", is a valid answer and stays.

# %% step-2
MISSING_1 = {6: 'not_applicable', 7: 'refusal', 8: 'dont_know', 9: 'no_answer'}
MISSING_2 = {66: 'not_applicable', 77: 'refusal', 88: 'dont_know', 99: 'no_answer'}
MISSING_4 = {6666: 'not_applicable', 7777: 'refusal', 8888: 'dont_know', 9999: 'no_answer'}

CODES = {var: MISSING_1 for var in ONE_DIGIT}
CODES.update({var: MISSING_2 for var in TWO_DIGIT})
CODES.update({
    'gndr': {9: 'no_answer'},
    'vote': {7: 'refusal', 8: 'dont_know', 9: 'no_answer'},
    'agea': {999: 'not_available'},
    'yrbrn': MISSING_4,
})
CODES = {var: codes for var, codes in CODES.items() if var in df.columns}

def recode_missing(data, codes):
    """Return a copy in which missing-value codes are NaN and
    <variable>_miss records why each value is missing."""
    out = data.copy()
    for var, mapping in codes.items():
        out[var + '_miss'] = out[var].map(mapping)
        out[var] = out[var].where(~out[var].isin(list(mapping)), np.nan)
    return out

clean = recode_missing(df, CODES)
clean.to_parquet(STEP1)
print('Saved:', STEP1)

# %% [markdown] step-3
# ## Step 3. Derived variables (Lab M1L4)
#
# The cell adds five variables. The originals stay unchanged.
#
# | Variable | From | Values |
# |---|---|---|
# | `edu3` | `eisced` | education: lower, medium, higher; code 55 ("other") becomes missing |
# | `vote_bin` | `vote` | 1 voted, 0 did not vote; "not eligible" becomes missing |
# | `agegroup` | `agea` | 15-29, 30-49, 50-69, 70+ |
# | `trstlgl3` | `trstlgl` | trust in the legal system: low (0-3), medium (4-6), high (7-10) |
# | `imsmetn_r` | `imsmetn` | reversed: 1 allow none to 4 allow many, so that higher means more open |

# %% step-3
edu_map = {1: 'lower', 2: 'lower',
           3: 'medium', 4: 'medium',
           5: 'higher', 6: 'higher', 7: 'higher'}
clean['edu3'] = pd.Categorical(clean['eisced'].map(edu_map),
                               categories=['lower', 'medium', 'higher'], ordered=True)
clean['vote_bin'] = clean['vote'].map({1: 1, 2: 0, 3: np.nan})
clean['agegroup'] = pd.cut(clean['agea'], bins=[14, 29, 49, 69, 120],
                           labels=['15-29', '30-49', '50-69', '70+'])
clean['trstlgl3'] = pd.cut(clean['trstlgl'], bins=[-1, 3, 6, 10],
                           labels=['low (0-3)', 'medium (4-6)', 'high (7-10)'])
clean['imsmetn_r'] = 5 - clean['imsmetn']

clean.to_parquet(STEP2)
print('Saved:', STEP2)

# %% [markdown] check
# ## Check the result
#
# The cell opens the saved files again and checks three things:
#
# 1. No missing-value code is left, and every missing answer has a reason.
# 2. The derived variables have the values listed in Step 3.
# 3. The whole path gives a known result. The published mean trust in the national parliament in Norway is 6.5 (source in the Data Annex). Your file should give the same number.

# %% check
step1, saved = pd.read_parquet(STEP1), pd.read_parquet(STEP2)
assert len(step1) == len(saved) == len(df), 'The number of respondents changed. Run all cells again from the top.'

for var, codes in CODES.items():
    valid_labels = {int(v) for v in meta.variable_value_labels.get(var, {})}
    declared = {v for v in valid_labels if any(r['lo'] <= v <= r['hi'] for r in meta.missing_ranges.get(var, []))}
    assert declared <= set(codes), f'{var}: your ESS file has other missing-value codes. Check the edition in the Data Annex.'
    assert not saved[var].isin(list(codes)).any(), f'{var} still contains missing-value codes.'
    assert saved[var].isna().sum() == saved[var + '_miss'].notna().sum(), f'{var}: some missing values have no reason.'

assert list(saved['edu3'].cat.categories) == ['lower', 'medium', 'higher']
assert set(saved['vote_bin'].dropna()) == {0, 1}
assert set(saved['imsmetn_r'].dropna()) == {1, 2, 3, 4}

if DATA_SOURCE == 'synthetic':
    print('Published figure: skipped. Synthetic data cannot reproduce it.')
else:
    r = saved[(saved['cntry'] == 'NO') & saved['trstprl'].notna()]
    mean = np.average(r['trstprl'], weights=r['pspwght'])
    print(f'Mean trust in parliament in Norway: {mean:.2f} (published: 6.5)')
    assert round(mean, 1) == 6.5, ('The result differs from the published figure. Check in the Data Annex '
                                   'that you downloaded the right round and edition.')
print('Catch-up is complete. You can close this notebook and open the lab you need.')

# %% [markdown] check
# **What next?** Open the lab you need and run it in the same environment: Colab labs find the files on your Google Drive. In Binder, open the lab in the same session, because the files disappear when it ends.
#
# The files contain answers of individual respondents. Keep them for yourself: do not publish them, and do not send them to online AI services.
