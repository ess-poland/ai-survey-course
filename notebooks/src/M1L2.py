"""Lab M1L2: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M1L2 — Your First ESS File
#
# **Research problem.** Later in this module you will compare political trust between countries. Before any comparison, you need a file in which every number is either a valid answer or an explicitly classified absence of one.
#
# **Estimated time:** 50 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **How to work.** Run the cells from top to bottom. Some cells contain a gap, written `___` and marked `# FILL IN`. Replace `___` with your own code before you run the cell; a cell with an empty gap does not run, and a message tells you which line to fill in. After most tasks a check cell tells you whether you can go on; do not edit check cells (they begin with `assert`). The answer key is on the lesson page.
#
# **New to Python?** To run a cell, click it and press Shift+Enter. Text after `#` is a comment for the reader; Python ignores it. If a cell stops with an error, read the last line of the message first: it usually says what is wrong. Correct the cell, run it again, and continue from there. Where you see **Hint**, click it for help with the gap.

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself.*

# %% course-config

# %% [markdown]
# ## Setup
#
# The next two cells are the same in every lab. The first prepares storage and paths; the second records library versions, which you can compare with the Library Versions annex.

# %% include setup

# %% include versions

# %% include gap-check

# %% [markdown] task-1
# ## Task 1. Download the ESS file
#
# 1. Register at the ESS Data Portal and open the integrated file of the round and edition named in the Data Annex.
# 2. Download the complete file, with all countries, in the `.sav` format (listed as SPSS). You do not need the SPSS program or any knowledge of it: Python reads the file. The course uses this format because it stores the meaning of the codes together with the data. Download the codebook too.
# 3. Unpack the archive. Put the `.sav` file in the `data/raw` folder of your project and name it `ess_integrated.sav`. Do not change its contents.
#
# The `data/raw` folder is inside the project folder printed by the setup cell. In Colab, open that folder in Google Drive and upload the file there. In Binder, upload the file in every session.
#
# The next cell checks that the file is in place.

# %% include data

# %% [markdown] task-2
# ## Task 2. Read the data and the metadata
#
# The complete file has several hundred variables. First read only the metadata (names and labels), which takes almost no memory. Then load the variables this course uses.
#
# What the cell below does, step by step:
#
# 1. `import ...` makes three libraries available: `numpy` and `pandas` for working with data, `pyreadstat` for reading the file.
# 2. The lists in square brackets name the variables to load. They are grouped by the number of digits in their codes, which you will need in Task 4.
# 3. `read_sav` returns two objects: `df`, a table with one row per respondent and one column per variable, and `meta`, the labels that describe it.
#
# Fill in the gap so that codes such as 77, 88 and 99 stay in the data as numbers.
#
# <details><summary><b>Hint</b></summary>
#
# The option `user_missing` answers the question "keep the missing-value codes?". It takes the value `True` (keep them) or `False` (replace them with empty cells). Write the word without quotation marks.
#
# </details>

# %% task-2
import numpy as np
import pandas as pd
import pyreadstat

_, meta_all = pyreadstat.read_sav(ESS_FILE, metadataonly=True)
print('Variables in the file:', len(meta_all.column_names))

ID_DESIGN = ['name', 'essround', 'edition', 'idno', 'cntry',
             'dweight', 'pspwght', 'pweight', 'anweight', 'stratum', 'psu']
ONE_DIGIT = ['polintr', 'imsmetn', 'imdfetn', 'impcntr', 'wrclmch', 'domicil', 'health', 'sclact']
TWO_DIGIT = ['trstprl', 'trstlgl', 'trstplc', 'trstplt', 'trstprt', 'stfdem', 'ppltrst', 'pplfair',
             'pplhlp', 'imbgeco', 'imueclt', 'imwbcnt', 'sclmeet', 'hinctnta', 'eisced', 'eduyrs']
OTHER = ['gndr', 'vote', 'agea', 'yrbrn']

wanted = ID_DESIGN + ONE_DIGIT + TWO_DIGIT + OTHER
columns = [v for v in wanted if v in meta_all.column_names]
print('Not in your file:', [v for v in wanted if v not in columns])

df, meta = pyreadstat.read_sav(ESS_FILE, usecols=columns, user_missing=True)  #? df, meta = pyreadstat.read_sav(ESS_FILE, usecols=columns, user_missing=___)  # FILL IN: True or False
print('Respondents and variables loaded:', df.shape)
print('Edition:', df['edition'].unique())

# %% [markdown] task-2
# The metadata work as a small codebook. The first line below prints the question label of `trstprl`. Fill in the gap in the second line, so that it prints the value labels of the same variable.
#
# <details><summary><b>Hint</b></summary>
#
# Square brackets look something up by name. Write the variable name between the quotation marks, exactly as in the first line.
#
# </details>

# %% task-2
print(meta.column_names_to_labels['trstprl'])      # question label
print(meta.variable_value_labels['trstprl'])       # value labels  #? print(meta.variable_value_labels['___'])       # value labels  # FILL IN: variable name

# %% task-2 check
assert df['trstprl'].isin([77, 88, 99]).any(), (
    'The codes 77, 88 and 99 were removed when the file was read. Go back to the cell that reads the file, '
    'set user_missing=True, run that cell again, and then run this one.')
print('Task 2: the codes are still in the data.')

# %% [markdown] task-3
# ## Task 3. Numbers without labels
#
# Many data sets come as CSV files: plain tables of values, without any description. The next cell shows what two of your variables look like in that format. Find the number 77 in the output.

# %% task-3
import io

csv_text = df[['trstprl', 'vote']].to_csv(index=False)
from_csv = pd.read_csv(io.StringIO(csv_text))
print(from_csv.dtypes)
print(from_csv['trstprl'].value_counts().sort_index())

# %% [markdown] task-3 student
# In Task 2 you printed the labels of `trstprl`. Look only at the output above, as if you had never seen those labels.
#
# 1. Can you tell what 77 means?
# 2. What would happen to the mean of `trstprl` if you computed it from this table?
#
# Answer in one or two sentences.
#
# *Your answer:*

# %% [markdown] task-3 solution
# **Answer.** No. The table contains only numbers, so nothing says that 77 means refusal; you would have to look it up in the codebook. A mean computed from this table would treat 77, 88 and 99 as answers on a scale from 0 to 10 and would be too high.

# %% [markdown] task-4
# ## Task 4. List the missing-value codes
#
# The codes depend on the number of digits a variable uses. The dictionaries below cover the common patterns. `vote` needs its own entry, which you will write. First look up in the codebook, or in the metadata, which of its codes stand for a missing answer.
#
# Run the next cell to see the labels of `vote`.

# %% task-4
print(meta.variable_value_labels['vote'])

# %% [markdown] task-4
# The next cell stores the codes in **dictionaries**. A dictionary is a list of pairs in curly brackets, `{code: 'reason'}`: on the left the number found in the data, on the right its meaning. `CODES` then gives each variable its own dictionary.
#
# Fill in the three gaps for `vote` with the numbers you found in the labels above.
#
# <details><summary><b>Hint</b></summary>
#
# In the labels printed above, find the numbers next to "Refusal", "Don't know" and "No answer". Write each number without quotation marks. The number 3, "Not eligible to vote", is a valid answer: it tells you something about the respondent, so it does not belong here.
#
# </details>

# %% task-4
MISSING_1 = {6: 'not_applicable', 7: 'refusal', 8: 'dont_know', 9: 'no_answer'}
MISSING_2 = {66: 'not_applicable', 77: 'refusal', 88: 'dont_know', 99: 'no_answer'}
MISSING_4 = {6666: 'not_applicable', 7777: 'refusal', 8888: 'dont_know', 9999: 'no_answer'}

CODES = {var: MISSING_1 for var in ONE_DIGIT}
CODES.update({var: MISSING_2 for var in TWO_DIGIT})
CODES.update({
    'gndr': {9: 'no_answer'},
    'vote': {7: 'refusal', 8: 'dont_know', 9: 'no_answer'},  #? 'vote': {___: 'refusal', ___: 'dont_know', ___: 'no_answer'},  # FILL IN: three codes
    'agea': {999: 'not_available'},
    'yrbrn': MISSING_4,                             # four-digit field
})
CODES = {var: codes for var, codes in CODES.items() if var in df.columns}   # variables present in your file

# %% [markdown] task-4
# The data file also declares which codes count as missing. Use that declaration to check your dictionary: every declared code must be in `CODES`, and no code in `CODES` may be the label of a valid answer.

# %% task-4 check
assert all(isinstance(code, (int, float)) for code in CODES['vote']), (
    'The gaps for vote are not filled. Go back to the cell that defines CODES, write three numbers, '
    'run that cell again, and then run this one.')
assert 3 not in CODES['vote'], 'On vote, 3 means "not eligible to vote". It is a valid answer.'
for var, codes in CODES.items():
    labelled = {int(value) for value in meta.variable_value_labels.get(var, {})}
    ranges = meta.missing_ranges.get(var, [])          # single codes, or a range such as 6 to 9
    declared = {value for value in labelled if any(r['lo'] <= value <= r['hi'] for r in ranges)}
    assert declared <= set(codes), f'{var}: codes missing from your dictionary: {declared - set(codes)}'
    assert not (labelled - declared) & set(codes), f'{var}: valid answers listed as missing: {(labelled - declared) & set(codes)}'
print(f'Task 4: the codes of {len(CODES)} variables agree with the file.')

# %% [markdown] task-5
# ## Task 5. Recode, and keep the reason
#
# A **function** is a named set of instructions that you can use many times. The function below goes through the variables one by one. For each variable:
#
# 1. The first line in the loop adds a column `<variable>_miss` with the reason why the value is missing. `map` looks up each value in the dictionary; a valid answer is not there, so its reason stays empty.
# 2. The second line replaces the missing-value codes with `NaN` ("not a number"), the sign `pandas` uses for an empty cell. `isin` asks whether a value is on a list, `~` means "not", and `where` keeps the values for which the condition is true.
#
# The order matters: once a code is `NaN`, its reason is lost.
#
# Fill in the gap: which dictionary holds the codes of the current variable?
#
# <details><summary><b>Hint</b></summary>
#
# Look at the line that begins with `for`. It gives two names: `var`, the name of the current variable, and a second name for its dictionary of codes. Write that second name. `list(...)` turns the dictionary into a list of its codes.
#
# </details>
#
# Running this cell prints nothing. It only defines the function; you use it in the next cells.

# %% task-5
def recode_missing(data, codes):
    """Return a copy in which missing-value codes are NaN and
    <variable>_miss records why each value is missing."""
    out = data.copy()
    for var, mapping in codes.items():
        out[var + '_miss'] = out[var].map(mapping)          # reason, or NaN if valid
        out[var] = out[var].where(~out[var].isin(list(mapping)), np.nan)  #? out[var] = out[var].where(~out[var].isin(list(___)), np.nan)  # FILL IN: name of the dictionary
    return out

# %% [markdown] task-5
# Test the function on four invented answers before you use it on real data: two valid answers, a refusal and a "don't know".

# %% task-5 check
test = recode_missing(pd.DataFrame({'trstprl': [4, 77, 88, 10]}), {'trstprl': MISSING_2})
print(test)
assert test['trstprl'].isna().tolist() == [False, True, True, False], (
    'Codes 77 and 88 should be NaN; 4 and 10 should stay. Go back to the cell that defines recode_missing, '
    'check the gap, run that cell again, and then run this one.')
assert test['trstprl_miss'].tolist()[1:3] == ['refusal', 'dont_know'], 'The reasons are not recorded.'
print('Task 5: the function works on a case with a known answer.')

# %% [markdown] task-6
# ## Task 6. Recode the file, verify, and save
#
# Which maximum should `trstprl` have after recoding? Decide before you run the cell.
#
# The first table compares `trstprl` before and after recoding: `count` is the number of valid values, `mean` the average, `min` and `max` the lowest and highest value. The second table shows how many values are missing for each reason; its `NaN` row counts respondents with a valid answer. These figures are unweighted: they describe the respondents, not a population.

# %% task-6
clean = recode_missing(df, CODES)

print(pd.DataFrame({'before': df['trstprl'].describe(), 'after': clean['trstprl'].describe()}).round(2))
print(clean['trstprl_miss'].value_counts(dropna=False))

# %% [markdown] task-6
# In the `after` column the maximum should be 10. The mean is lower than before, because 77, 88 and 99 no longer count as answers.
#
# Now save the result. The Parquet format keeps the table with its column types; later labs read this file.

# %% task-6
clean.to_parquet(CLEAN / 'ess_clean_step1.parquet')   # used by Labs M1L3 and M1L4
print('Saved:', CLEAN / 'ess_clean_step1.parquet')

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).

# %% completion
saved = pd.read_parquet(CLEAN / 'ess_clean_step1.parquet')
assert len(saved) == len(df), 'The number of respondents changed.'
assert saved['trstprl'].max() == 10 and saved['trstprl'].min() == 0, 'trstprl still contains missing-value codes.'
for var, codes in CODES.items():
    assert var + '_miss' in saved, f'No reason column for {var}.'
    assert not saved[var].isin(list(codes)).any(), f'{var} still contains missing-value codes.'
    assert saved[var].isna().sum() == saved[var + '_miss'].notna().sum(), f'{var}: some missing values have no reason.'
print('Lab M1L2 is complete.')
