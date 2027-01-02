"""Lab M2L4: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M2L4 — Multiple Imputation in a Reproducible Pipeline
#
# **Research problem.** How much do the conclusions of a model depend on how you treat missing answers?
#
# You fit one model of satisfaction with democracy for Italy and deal with the missing answers in three ways:
#
# | Variant | What happens to people with a missing answer |
# |---|---|
# | A. Complete cases | they are left out of the analysis |
# | B. Mean imputation | every gap is filled with the average |
# | C. Multiple imputation | every gap is filled several times with different plausible values |
#
# The lab is also an exercise in order: everything runs from the original ESS file to the final table, in one notebook, without files prepared earlier. This is called a **pipeline**. Videos 2.4.2 to 2.4.4 use the same country and the same model, so you can compare your results with theirs.
#
# **Estimated time:** 50 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** You need only the ESS file `ess_integrated.sav` in the folder `data/raw` of your project, the same file as in Lab M1L2. Files saved in other labs are not used.

# %% include how-to-work

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself. The written answers are examples: yours can be worded differently and still be correct.*

# %% course-config

# %% [markdown]
# ## Setup
#
# The next cells prepare storage and paths, record library versions, and check that the ESS file is in place.

# %% include setup

# %% include versions

# %% include data

# %% include gap-check

# %% [markdown] tools
# **The imputation library.** The lab uses `miceforest`. In Google Colab the next cell installs it first, which takes a few seconds. If the library does not work on your computer, the cell chooses a tool from `scikit-learn` instead and tells you so. You can do the whole lab with either of them; the results differ slightly.

# %% tools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

if 'google.colab' in sys.modules:
    # %pip install -q miceforest==6.0.5
    pass
try:
    import miceforest as mf
    ENGINE = 'miceforest'
    print('Imputation library: miceforest', mf.__version__)
except (ImportError, OSError):                     # for example on a Mac without the library libomp
    import sklearn
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer
    ENGINE = 'scikit-learn'
    print('miceforest does not work here, so the notebook uses scikit-learn', sklearn.__version__)
    print('Your results for multiple imputation will differ slightly from the videos and the answer key.')

# %% [markdown] task-1
# ## Task 1. Build the pipeline
#
# ### 1a. All decisions in one place
#
# Nothing to fill in. The next cell is the **configuration**: it holds every value that someone might want to change. The rest of the notebook uses the names on the left and never repeats the values. To analyse another country you would change one line.
#
# | Name | What it holds |
# |---|---|
# | `COUNTRY` | the country, as a two-letter code |
# | `MODEL_VARS` | the variables of the model; the first one is the outcome |
# | `WEIGHT`, `CLUSTER` | the analysis weight and the sampling unit (PSU) |
# | `M_IMPUTE` | how many completed copies of the data to make in Variant C |
# | `SEED` | the starting point for random numbers, so that you can repeat the analysis exactly |
# | `FORMULA` | the model: the outcome, the sign `~`, then the predictors |

# %% task-1
# --- Configuration: the only cell to edit when you change the analysis ---
RAW_FILE   = ESS_FILE
COUNTRY    = 'IT'
MODEL_VARS = ['stfdem', 'agea', 'gndr', 'edu_num', 'ppltrst', 'polintr', 'hinctnta']
WEIGHT     = 'anweight'
CLUSTER    = 'psu'
M_IMPUTE   = 5
SEED       = 42
FORMULA    = 'stfdem ~ C(gndr) + I(agea / 10) + edu_num + ppltrst + polintr + hinctnta'

if DATA_SOURCE == 'synthetic':
    COUNTRY = 'AT'                                 # the synthetic file has no Italy

# %% [markdown] task-1
# The variables are:
#
# | Variable | What it holds | Scale |
# |---|---|---|
# | `stfdem` | satisfaction with the way democracy works in the country (**outcome**) | 0 extremely dissatisfied to 10 extremely satisfied |
# | `agea` | age; `I(agea / 10)` in the formula counts it in tens of years | years |
# | `gndr` | gender | 1 man, 2 woman |
# | `edu_num` | education, made from `eisced` | 1 lowest to 7 highest level |
# | `ppltrst` | trust in other people | 0 to 10 |
# | `polintr` | interest in politics | 1 very interested to 4 not at all interested |
# | `hinctnta` | household income, in ten groups (deciles) of the country | 1 lowest to 10 highest |
#
# Remember that a **higher** value of `polintr` means **less** interest.
#
# ### 1b. Functions: one step, one name
#
# Nothing to fill in. A **function** is a piece of code with a name. You write it once and call it by its name as often as you need. `def` starts the definition; the sentence in triple quotation marks says what the function does. Running this cell only teaches Python the functions. No data are read yet.
#
# - `load` reads the chosen columns from the ESS file. The file itself is never changed.
# - `recode` replaces codes such as 77 ("refusal") with empty values (`NaN`) and keeps the reason in a column that ends in `_miss`. It also makes `edu_num`. In `eisced`, codes 0 and 55 are not levels of education, so they become missing too.
# - `fit` estimates the model with the weight and with standard errors clustered by sampling unit, as in Lab M2L1. It first leaves out people with a missing value on any variable of the model. Most programs do this without telling you; here you see it in the code.

# %% task-1
import pyreadstat

MISSING_1 = {6: 'not_applicable', 7: 'refusal', 8: 'dont_know', 9: 'no_answer'}
MISSING_2 = {66: 'not_applicable', 77: 'refusal', 88: 'dont_know', 99: 'no_answer'}
CODES = {'stfdem': MISSING_2, 'ppltrst': MISSING_2, 'hinctnta': MISSING_2, 'polintr': MISSING_1,
         'gndr': {9: 'no_answer'}, 'agea': {999: 'not_available'},
         'eisced': {0: 'no_level', 55: 'other', **MISSING_2}}

def load(path, variables):
    """Read the chosen columns of the ESS file."""
    data, _ = pyreadstat.read_sav(path, usecols=variables, user_missing=True)
    return data

def recode(data, codes):
    """Missing-value codes become NaN; the reason is kept in <variable>_miss."""
    out = data.copy()
    for var, mapping in codes.items():
        out[var + '_miss'] = out[var].map(mapping)
        out[var] = out[var].where(~out[var].isin(list(mapping)), np.nan)
    out['edu_num'] = out['eisced']
    return out

def fit(data, weighted=True):
    """Linear model; incomplete rows are left out; standard errors clustered by PSU."""
    used = data.dropna(subset=MODEL_VARS)
    w = used[WEIGHT] / used[WEIGHT].mean() if weighted else np.ones(len(used))
    return smf.wls(FORMULA, data=used, weights=w).fit(cov_type='cluster', cov_kwds={'groups': used[CLUSTER]})

print('Functions ready: load, recode, fit')

# %% [markdown] task-1
# ### 1c. From the ESS file to clean data
#
# Nothing to fill in. Two functions, one line: first `load`, then `recode`. The next line keeps one country. The result is stored under the name `d`.

# %% task-1
d = recode(load(RAW_FILE, list(CODES) + ['cntry', WEIGHT, CLUSTER]), CODES)
d = d[d['cntry'] == COUNTRY].reset_index(drop=True)
print(f'Country: {COUNTRY}, respondents: {len(d)}')
d[MODEL_VARS].agg(['min', 'max'])

# %% [markdown] task-1
# Compare the lowest and highest values with the scales in the table in 1a. Income must not go above 10. If you saw 77 or 88 here, the codes would still be in the data, and the imputation would treat a refusal as a very high income.

# %% task-1 check
assert len(d) > 0, f'There are no respondents from {COUNTRY} in this file. Country codes are written in capital letters, for example IT.'
assert d['hinctnta'].max() <= 10 and d['stfdem'].max() <= 10, 'Codes for missing answers are still in the data. Run the cells again from Task 1a.'
print('Task 1: the data are ready.')

# %% [markdown] task-2
# ## Task 2. Who disappears?
#
# ### 2a. Count the gaps
#
# Nothing to fill in. Variant A can use only people who answered **every** question in the model. For each variable the table shows:
#
# - **missing (%)**: the share of respondents without an answer;
# - **lost only here**: how many people drop out because of this variable **alone**. They answered all the other questions.

# %% task-2
complete = d[MODEL_VARS].notna().all(axis=1)       # True for people who answered everything
gaps = d[MODEL_VARS].isna()
missing = pd.DataFrame({'missing (%)': 100 * gaps.mean(),
                        'lost only here': [(gaps[v] & (gaps.sum(axis=1) == 1)).sum() for v in MODEL_VARS]})
print(f'Respondents: {len(d)}, complete: {complete.sum()}, incomplete: {(~complete).sum()} ({100 * (~complete).mean():.0f}%)')
missing.round(1)

# %% [markdown] task-2
# Which variable removes the most people from the model? Write its name from the first column of the table, between the quotation marks.
#
# <details><summary><b>Hint</b></summary>
#
# Look for the highest number in the column "lost only here". Copy the name at the beginning of that row exactly as it is written.
#
# </details>

# %% task-2
MAIN_GAP = 'hinctnta'  #? MAIN_GAP = '___'  # FILL IN: a variable name from the table

# %% task-2 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
assert MAIN_GAP in MODEL_VARS, f'"{MAIN_GAP}" is not in the table. Copy a name from its first column: {", ".join(MODEL_VARS)}. {fix}'
largest = missing['lost only here'].idxmax()
assert MAIN_GAP == largest, (
    f'{MAIN_GAP} alone removes {missing.loc[MAIN_GAP, "lost only here"]} people. Another variable removes more. {fix}')
print(f'Task 2a: correct. {MAIN_GAP} alone removes {missing.loc[MAIN_GAP, "lost only here"]} people who answered everything else.')
print('\nWhy is the answer missing?')
print(d[MAIN_GAP + '_miss'].value_counts().to_string())

# %% [markdown] task-2
# The last lines show the reasons. Look for `not_applicable`. Such an answer is missing by design: the question did not concern this person, so there is nothing to impute. Refusals and "don't know" are different. These people do have an income, but we do not know it.
#
# ### 2b. Are they like the others?
#
# Leaving people out is harmless only if they do not differ from those who stay. You can check this on the questions they did answer. Nothing to fill in. All numbers are weighted.

# %% task-2
def weighted_mean(data, variable):
    known = data.dropna(subset=[variable])
    return np.average(known[variable], weights=known[WEIGHT])

d['higher_edu'] = (100 * (d['edu_num'] >= 5)).where(d['edu_num'].notna())
rows = {'satisfaction with democracy (0-10)': 'stfdem', 'age': 'agea', 'higher education (%)': 'higher_edu',
        'trust in people (0-10)': 'ppltrst', 'interest in politics (1 high, 4 low)': 'polintr'}
pd.DataFrame({'stay in Variant A': {name: weighted_mean(d[complete], v) for name, v in rows.items()},
              'disappear': {name: weighted_mean(d[~complete], v) for name, v in rows.items()}}).round(2)

# %% [markdown] task-2
# **How to read it.** In Italy the two groups have similar education, trust and interest. They differ in the first row: the people who disappear are **less satisfied with democracy**, and this is the outcome of the model. So Variant A describes a more satisfied group than the whole sample. (In Poland, shown in Video 2.4.1, the people who disappear are younger and less educated, and satisfaction is almost the same in both groups. Every country has to be checked separately.)

# %% [markdown] task-3
# ## Task 3. Variant A: complete cases
#
# Nothing to fill in. `fit(d)` leaves out everyone with a missing answer and estimates the model. The cell prints the coefficient and its standard error (SE) for each predictor.

# %% task-3
LABELS = {'C(gndr)[T.2.0]': 'woman (versus man)', 'I(agea / 10)': 'age, per 10 years', 'edu_num': 'education, per level',
          'ppltrst': 'trust in people, per point', 'polintr': 'less interest in politics, per step',
          'hinctnta': 'income, per decile'}

def table(result):
    """Estimates and standard errors of one fitted model."""
    return pd.DataFrame({'estimate': result.params, 'se': result.bse}).loc[list(LABELS)]

model_a = fit(d)
print(f'Variant A uses {int(model_a.nobs)} of {len(d)} respondents.')
table(model_a).rename(index=LABELS).round(3)

# %% [markdown] task-3
# **How to read it.** Take the last row. People one income decile higher are, on average, more satisfied with democracy by this number of points on the scale from 0 to 10, when the other variables are equal.

# %% [markdown] task-4
# ## Task 4. Variant B: fill in the mean
#
# Nothing to fill in. Every missing answer is replaced with the average of the variable. Gender is left alone: an average of 1 and 2 would have no meaning, and in ESS data gender is hardly ever missing.
#
# The cell then compares income before and after. The **standard deviation** says how widely people differ.

# %% task-4
d_mean = d.copy()
for var in MODEL_VARS:
    if var != 'gndr':
        d_mean[var] = d[var].fillna(d[var].mean())

spread = {'people who answered': d['hinctnta'], 'after filling in the mean': d_mean['hinctnta']}
print(pd.DataFrame({'mean income': {k: v.mean() for k, v in spread.items()},
                    'standard deviation': {k: v.std() for k, v in spread.items()}}).round(2).to_string())

model_b = fit(d_mean)
print(f'\nVariant B uses {int(model_b.nobs)} of {len(d)} respondents.')
table(model_b).rename(index=LABELS).round(3)

# %% [markdown] task-4
# **How to read it.** The mean has not changed, but the standard deviation has become smaller. Hundreds of people now have exactly the same, average income. The model treats these invented incomes as real answers.

# %% [markdown] task-5
# ## Task 5. Variant C: multiple imputation
#
# ### 5a. What should the imputation model know?
#
# Multiple imputation predicts each missing answer from the other variables, and adds random variation, because no prediction is certain. It does so several times, so you get several completed copies of the data. Real answers are the same in all copies. Only the filled-in values differ.
#
# These variables help to predict the gaps: age, gender, education, trust, interest in politics, income, and the weight. One question is left. Satisfaction with democracy is the **outcome** of your model. Should it also be used to predict the missing incomes?
#
# | Word | What it means |
# |---|---|
# | `yes` | satisfaction helps to predict the missing incomes |
# | `no` | missing incomes are predicted without satisfaction |
#
# <details><summary><b>Hint</b></summary>
#
# Suppose that income and satisfaction are related. If incomes are filled in by a method that knows nothing about satisfaction, will they be related to it? Video 2.4.2 discusses this in the part about tools.
#
# </details>

# %% task-5
USE_OUTCOME = 'yes'  #? USE_OUTCOME = '___'  # FILL IN: yes or no

# %% task-5 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
assert USE_OUTCOME in ('yes', 'no'), f'You wrote "{USE_OUTCOME}". Write yes or no, in small letters. {fix}'
assert USE_OUTCOME == 'yes', (
    'It may look like cheating to use the outcome, but leaving it out does harm. The filled-in incomes would be unrelated '
    f'to satisfaction, and the coefficient of income would be pulled towards zero. {fix}')
IMPUTE_VARS = MODEL_VARS + [WEIGHT]
print('Task 5a: correct. The imputation model uses:', ', '.join(IMPUTE_VARS))

# %% [markdown] task-5
# Nothing to fill in. The next cell defines the function `impute` and uses it twice: with the outcome, as you decided, and without it, to show what would have happened. For each version it fits your model to all completed copies and prints the average coefficient of income.
#
# **This takes a while:** about half a minute in Google Colab, up to two minutes in Binder. While a cell is working, you see a turning circle or a star `[*]` next to it. The cell prints a line after each step, so wait for the line "Time". In the code, `mice(5)` means that the method goes through all variables five times, and `num_threads=2` keeps the calculation fast on computers with many processors.

# %% task-5
import time

def impute(data, m, seed, variables):
    """Return m copies of the data in which the gaps in `variables` are filled."""
    gaps_in = data[variables].reset_index(drop=True)
    if ENGINE == 'miceforest':
        kernel = mf.ImputationKernel(gaps_in, num_datasets=m, random_state=seed)
        kernel.mice(5, num_threads=2)
        filled = [kernel.complete_data(dataset=i) for i in range(m)]
    else:
        filled = []
        for i in range(m):
            imputer = IterativeImputer(sample_posterior=True, max_iter=20, random_state=seed + i)
            one = pd.DataFrame(imputer.fit_transform(gaps_in), columns=variables)
            one['gndr'] = one['gndr'].round().clip(1, 2)       # gender must stay 1 or 2
            filled.append(one)
    return [data.reset_index(drop=True).assign(**{v: one[v].to_numpy() for v in variables}) for one in filled]

start = time.time()
print('Working: imputation with the outcome ...', flush=True)
copies = impute(d, M_IMPUTE, SEED, IMPUTE_VARS)
print('Working: imputation without the outcome ...', flush=True)
copies_without = impute(d, M_IMPUTE, SEED, [v for v in IMPUTE_VARS if v != 'stfdem'])
print(f'Time: {time.time() - start:.0f} seconds\n')

fits = [fit(copy) for copy in copies]
print(f"Income coefficient, outcome used:     {np.mean([r.params['hinctnta'] for r in fits]):.3f}")
print(f"Income coefficient, outcome left out: {np.mean([fit(copy).params['hinctnta'] for copy in copies_without]):.3f}")
print(f"\nStandard deviation of income: answers {d['hinctnta'].std():.2f}, mean imputation {d_mean['hinctnta'].std():.2f}, "
      f"multiple imputation {np.mean([copy['hinctnta'].std() for copy in copies]):.2f}")

# %% [markdown] task-5
# **How to read it.** Without the outcome the coefficient of income is much smaller. This is not a finding about Italy. It is a mistake made by the method. The last line shows a second advantage over Variant B: people keep differing in income almost as much as those who answered.
#
# ### 5b. Five answers instead of one
#
# Nothing to fill in. You now have five completed copies and five sets of results. The cell shows the income coefficient in each.

# %% task-5
pd.DataFrame({f'copy {i + 1}': table(r).loc['hinctnta'] for i, r in enumerate(fits)}).round(3)

# %% [markdown] task-5
# Which number do you report? The coefficient is simple: the average of the five. The uncertainty is not. It has **two sources**: the usual uncertainty of a sample, and the differences between the copies, which exist because you do not know the real answers. **Rubin's rules** put them together.
#
# Work them out once by hand, on an invented example with only **two** copies. In the first copy the coefficient is 2, in the second it is 4. The standard error is 1 in both.
#
# | Step | Calculation | Result |
# |---|---|---|
# | 1. Coefficient: the average | (2 + 4) / 2 | 3 |
# | 2. First source: the average of the **squared** standard errors | (1² + 1²) / 2 | 1 |
# | 3. Differences between copies: squared distances from the average, added up and divided by the number of copies minus 1 | ((2 − 3)² + (4 − 3)²) / (2 − 1) | 2 |
# | 4. Second source: step 3 times (1 + 1 / number of copies) | 2 × (1 + 1/2) | 3 |
# | 5. Total variance: both sources together | result of step 2 + result of step 4 | ? |
# | 6. Standard error: the square root of step 5 | √ ? | |
#
# What is the result of step 5? Write one number, without quotation marks.
#
# <details><summary><b>Hint</b></summary>
#
# Step 2 gave 1 and step 4 gave 3. Add them.
#
# </details>

# %% task-5
TOTAL_VARIANCE = 4  #? TOTAL_VARIANCE = ___  # FILL IN: one number, the result of step 5

# %% task-5 check
fix = 'Correct the number in the cell above, RUN THAT CELL, and only then run this one.'
assert type(TOTAL_VARIANCE) in (int, float), f'You wrote {TOTAL_VARIANCE!r}. Write one number, without quotation marks or brackets. {fix}'
print(f'First source (step 2): 1\nSecond source (step 4): 3\nTogether: 1 + 3 = {1 + 3}, and you wrote {TOTAL_VARIANCE}')
assert TOTAL_VARIANCE != 2, f'2 is the standard error (step 6). The gap asks for step 5, before the square root. {fix}'
assert TOTAL_VARIANCE == 4, f'Step 5 adds the results of step 2 and step 4. {fix}'
print(f'Task 5b: correct. Standard error: square root of {TOTAL_VARIANCE} = {TOTAL_VARIANCE ** 0.5:.0f}. '
      'Each copy alone claimed a standard error of 1.')

# %% [markdown] task-5
# ### 5c. Test the function, then use it
#
# Nothing to fill in. The function `pool_rubin` from Reading R2.4 does the same calculation for all coefficients at once. Before you trust a function, test it on a case whose answer you know. You have just calculated one: the coefficient must be 3 and the standard error 2.
#
# The function also returns `share_due_to_missing`: the part of the total variance that comes from the second source. In the example it is 3 out of 4, that is 0.75.

# %% task-5
from types import SimpleNamespace

def pool_rubin(results):
    """Combine the results from several completed copies with Rubin's rules."""
    m = len(results)
    Q = pd.concat([r.params for r in results], axis=1)             # coefficients, one column per copy
    U = pd.concat([r.bse ** 2 for r in results], axis=1)           # squared standard errors
    q_bar, u_bar, b = Q.mean(axis=1), U.mean(axis=1), Q.var(axis=1, ddof=1)
    total = u_bar + (1 + 1 / m) * b
    return pd.DataFrame({'estimate': q_bar, 'se': np.sqrt(total),
                         'share_due_to_missing': (1 + 1 / m) * b / total})

example = [SimpleNamespace(params=pd.Series({'x': value}), bse=pd.Series({'x': 1.0})) for value in (2.0, 4.0)]
test = pool_rubin(example).loc['x']
assert np.allclose(test, [3, 2, 0.75]), 'pool_rubin does not give the result calculated by hand. Do not change the function; run this cell again.'
print(f"Test passed: coefficient {test['estimate']:.0f}, standard error {test['se']:.0f}, share {test['share_due_to_missing']:.2f}\n")

pooled = pool_rubin(fits).loc[list(LABELS)]
print(f'Variant C, {M_IMPUTE} copies with {len(d)} respondents each:')
pooled.rename(index=LABELS).round(3)

# %% [markdown] task-5
# **How to read it.** The last column shows how much of the uncertainty comes from missing answers. If it is large, the conclusion about this variable depends heavily on the imputation, and the report should say so. With only five copies this share is itself a rough estimate. The optional part at the end shows a more exact one.
#
# ### 5d. What do you have to assume?
#
# Every treatment of missing answers rests on an assumption about **why** they are missing. The three possibilities from Lesson 1.3, for income:
#
# | Name | The chance that income is missing ... |
# |---|---|
# | `MCAR` | is the same for everyone, as if decided by a coin |
# | `MAR` | depends only on things we know about the person and use in the imputation: age, education, satisfaction and so on |
# | `MNAR` | depends on the income itself, even among people who are alike in everything we know |
#
# Multiple imputation does not need the strictest assumption, a coin toss. But it cannot repair everything either. Which assumption is **enough** for it to give correct results? Write one of the three names.
#
# <details><summary><b>Hint</b></summary>
#
# The gaps are predicted from the variables that we know. So the reasons for the gaps must also be contained in the variables that we know. See section 6 of Reading R2.4.
#
# </details>

# %% task-5
ASSUMPTION = 'MAR'  #? ASSUMPTION = '___'  # FILL IN: MCAR, MAR or MNAR

# %% task-5 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
assert ASSUMPTION in ('MCAR', 'MAR', 'MNAR'), f'You wrote "{ASSUMPTION}". Write MCAR, MAR or MNAR, in capital letters. {fix}'
assert ASSUMPTION != 'MCAR', (
    'Under MCAR multiple imputation works too, but it does not need such a strict assumption. '
    f'And Task 2b gives reasons to doubt it. {fix}')
assert ASSUMPTION != 'MNAR', (
    'If people hide their income because of the income itself, the known variables cannot tell us what is missing, '
    f'and multiple imputation does not remove the error. {fix}')
print('Task 5d: correct. This is an assumption. The data cannot prove it, because that would require the missing answers.')

# %% [markdown] task-6
# ## Task 6. Compare the three variants
#
# ### 6a. One table and one chart
#
# Nothing to fill in. The cell collects the results of all variants and adds 95% confidence intervals. It does this twice: with the analysis weight and without it. The first table and the chart show the **weighted** results, which are the ones to report.

# %% task-6
VARIANTS = {'A complete cases': [d], 'B mean imputation': [d_mean], 'C multiple imputation': copies}

def compare(weighted):
    """Estimates, standard errors and 95% intervals of the three variants."""
    parts = []
    for name, datasets in VARIANTS.items():
        models = [fit(data, weighted) for data in datasets]
        out = pool_rubin(models) if len(models) > 1 else table(models[0])
        out = out.loc[list(LABELS), ['estimate', 'se']].rename(index=LABELS)
        out['low'], out['high'] = out['estimate'] - 1.96 * out['se'], out['estimate'] + 1.96 * out['se']
        parts.append(out.assign(variant=name, n=int(models[0].nobs)))
    return pd.concat(parts).rename_axis('predictor').reset_index().assign(weighted=weighted)

def side_by_side(results):
    """One row per predictor; estimate and (standard error) for each variant."""
    cells = results.assign(text=[f'{e:.3f} ({s:.3f})' for e, s in zip(results['estimate'], results['se'])])
    return cells.pivot(index='predictor', columns='variant', values='text').loc[list(LABELS.values())]

weighted = compare(True)
unweighted = compare(False)

fig, ax = plt.subplots(figsize=(9, 4.6))
styles = [('#D55E00', 's'), ('#777777', '^'), ('#0072B2', 'o')]
rows = np.arange(len(LABELS))[::-1]
for shift, (name, (color, marker)) in zip((0.22, 0, -0.22), zip(VARIANTS, styles)):
    r = weighted[weighted['variant'] == name]
    ax.errorbar(r['estimate'], rows + shift, xerr=1.96 * r['se'], fmt=marker, color=color, capsize=3,
                label=f"{name} (n = {r['n'].iloc[0]})")
ax.axvline(0, color='black', linewidth=0.8)
ax.set_yticks(rows, list(LABELS.values()))
ax.set_xlabel('Difference in satisfaction with democracy (points, 95% confidence interval)')
ax.set_title(f'Three treatments of missing answers, {COUNTRY}')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
fig.tight_layout()
plt.show()
print('Weighted: estimate (standard error)')
side_by_side(weighted)

# %% [markdown] task-6
# **How to read it.** Start with the chart. Each predictor has three lines. If they lie in the same place, the treatment of missing answers does not matter for this predictor. In Italy, look at four rows:
#
# - **Income.** All variants agree that people with higher incomes are more satisfied. Variant B gives the smallest coefficient. Its standard error is **not** smaller than in Variant C, because filling in the mean made incomes less varied, and a predictor with less variation says less.
# - **Interest in politics.** This question was answered by almost everyone. Still, its coefficient changes a great deal between A and the other two. Variant A loses over a thousand people, most of them only because they did not give their **income**, and among those people the link between interest and satisfaction is stronger.
# - **Age.** With Variant A alone you would report that older people are more satisfied: the interval lies just above zero. When everyone is kept, nothing is left of this difference.
# - **Education.** The estimates even have different signs, but all intervals contain zero. None of the variants settles whether education matters here.
#
# Compare also the standard errors of trust, interest and education: A has the largest ones, because it uses the fewest people. For most predictors B has slightly smaller errors than C. It claims more certainty than it has, because it treats the filled-in values as real answers.
#
# The next table shows the same results **without** the weight. Nothing to fill in.

# %% task-6
print('Unweighted: estimate (standard error)')
side_by_side(unweighted)

# %% [markdown] task-6
# If the two tables are similar, the differences between the sample and the population do not matter much for this model. You still report the weighted one.
#
# ### 6b. Does a second run give the same result?
#
# Imputation uses random numbers. A reader who runs your notebook should get the same table. The cell imputes the data again: once with the same seed and once with another one. Nothing to fill in. It takes about as long as the cell in Task 5a, and prints each result as soon as it is ready.

# %% task-6
def income_result(seed):
    result = pool_rubin([fit(copy) for copy in impute(d, M_IMPUTE, seed, IMPUTE_VARS)]).loc['hinctnta']
    return result['estimate'], result['se']

def show(name, result):
    print(f'{name:22s} income {result[0]:.4f} (SE {result[1]:.4f})', flush=True)

first = tuple(pooled.loc['hinctnta', ['estimate', 'se']])
show(f'seed {SEED}, first run', first)
again = income_result(SEED)
show(f'seed {SEED}, second run', again)
show(f'seed {SEED + 1}', income_result(SEED + 1))
assert np.allclose(first, again), 'The two runs with the same seed differ. Restart the notebook and run all cells from the top.'
print('The same seed gives the same result.')

# %% [markdown] task-6
# The same seed repeats the result exactly. Another seed changes it a little. Without a seed nobody, including you, could check your table.

# %% [markdown] task-7
# ## Task 7. Report
#
# ### 7a. Which variant do you report?
#
# Which variant would you put in the main table of your report? Write one letter:
#
# | Letter | Variant |
# |---|---|
# | `A` | complete cases |
# | `B` | mean imputation |
# | `C` | multiple imputation |
#
# <details><summary><b>Hint</b></summary>
#
# Which variant keeps all respondents **and** admits that the filled-in values are uncertain?
#
# </details>

# %% task-7
REPORT = 'C'  #? REPORT = '___'  # FILL IN: A, B or C

# %% task-7 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
assert REPORT in ('A', 'B', 'C'), f'You wrote "{REPORT}". Write A, B or C, as a capital letter. {fix}'
assert REPORT != 'B', (
    'Mean imputation treats invented values as answers and makes people look more alike than they are. '
    f'There is no research question for which this is a good main result. {fix}')
if REPORT == 'A':
    print('Task 7a: accepted, but you have to defend it. Variant A is fine if the people who disappear do not differ '
          'in ways that matter for the model. Look again at the first row of the table in Task 2b and deal with it in your conclusion. '
          'Most researchers would report C here and mention A as a check.')
else:
    print('Task 7a: correct. Report C as the main result and mention A as a check.')

# %% [markdown] task-7
# ### 7b. Save the results
#
# Nothing to fill in. The cell saves one file with all results, weighted and unweighted, in the folder `outputs`. It holds results only, no answers of respondents. You can delete it at any time: the pipeline will make it again.

# %% task-7
results = pd.concat([weighted, unweighted], ignore_index=True)
results.insert(0, 'country', COUNTRY)
results.round(4).to_csv(OUT / 'm2l4_comparison.csv', index=False)
print('Saved:', OUT / 'm2l4_comparison.csv', '| rows:', len(results))

# %% [markdown] task-7
# ### 7c. The conclusion
#
# Write about five sentences:
#
# 1. How many people would be lost without imputation, and which question is the main reason?
# 2. Which variant do you report, and what do you assume about why answers are missing?
# 3. Which result is the same in all three variants? Give the coefficient and the standard error or interval.
# 4. Which result depends on the treatment of missing answers?
# 5. What can still be wrong?

# %% [markdown] task-7 student
# *Your conclusion:*

# %% [markdown] task-7 solution
# **Example.** Only 1,803 of 2,865 respondents in Italy answered every question in the model; most of the others did not give their household income. I report multiple imputation with five copies, which assumes that the gaps depend only on the variables used in the imputation (MAR). In all three variants people with higher incomes are more satisfied with democracy; with multiple imputation the difference is 0.12 points per income decile (95% CI 0.06 to 0.18). The result for interest in politics depends on the treatment: each step towards less interest goes with 0.35 points less satisfaction after imputation, but only 0.20 among complete cases, because this link is stronger among the people who disappear. Most missing incomes are refusals, so if people refuse because of the income itself, multiple imputation does not remove the error.

# %% [markdown] task-7
# Python cannot judge your conclusion. Check it yourself:
#
# - [ ] Do you give the number of respondents with and without imputation?
# - [ ] Do you name the assumption, and say that it cannot be proved?
# - [ ] Is the direction of `polintr` right? A higher value means less interest.
# - [ ] Do you avoid saying that imputation "recovered" the missing answers?
# - [ ] Do you avoid saying that income **causes** satisfaction?
# - [ ] Do the numbers agree with the table in Task 6a?

# %% [markdown] optional
# ## Optional: forty copies instead of five
#
# This part is not assessed. Five copies keep the lab short. A common rule of thumb says: make at least as many copies as the percentage of incomplete respondents (Task 2a). For Italy this means about 40.
#
# To run it, change `False` to `True` in the first line. The cell keeps the five copies you already have and makes 35 more, five at a time, each time with another seed. This takes two to three minutes in Google Colab and longer in Binder. A line appears after every five copies, so you can see that it is working.
#
# **Afterwards change `True` back to `False`.** Otherwise *Restart session and run all* will also take a few minutes longer.

# %% optional
RUN_40 = False                                     # change to True to make 40 copies

if RUN_40:
    start = time.time()
    many_fits = list(fits)                         # the five results from Task 5
    for step in range(1, 8):
        more = impute(d, 5, SEED + 100 * step, IMPUTE_VARS)
        many_fits += [fit(copy) for copy in more]
        print(f'{len(many_fits)} copies ready, {time.time() - start:.0f} seconds', flush=True)
    many = pool_rubin(many_fits).loc[list(LABELS)]
    print()
    print(pooled.join(many, lsuffix=f' ({len(fits)} copies)', rsuffix=f' ({len(many_fits)} copies)').rename(index=LABELS).round(3).T.to_string())
else:
    print('Not run. Change RUN_40 to True in the first line if you want to see the results with 40 copies.')

# %% [markdown] optional
# **How to read it.** The coefficients and standard errors should change little. The share of uncertainty due to missing answers can change more: with five copies it is measured from only five numbers.

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*). If you ran the optional part, set `RUN_40` back to `False` first. In this lab the second step is part of the task: a pipeline is finished only when it runs from the original file to the table in one go.

# %% completion
assert len(copies) == M_IMPUTE and not any(copy[MODEL_VARS].isna().any().any() for copy in copies), 'The completed copies are missing or have gaps. Run the cells of Task 5.'
assert set(results['variant']) == set(VARIANTS) and results['weighted'].nunique() == 2, 'The comparison is not complete. Run the cells of Tasks 6a and 7b.'
assert (OUT / 'm2l4_comparison.csv').exists(), 'The table is not saved. Run the cell in Task 7b.'
print('Lab M2L4 is complete.')

# %% [markdown] completion
# **What to take from this lab.** Leaving out incomplete respondents is also a decision, and it changes results for variables that have hardly any gaps. Filling in the mean is never a good repair. Multiple imputation keeps everyone and adds the uncertainty about the missing answers, but it rests on an assumption that you have to state.
#
# **To repeat the lab for another country**, change `COUNTRY` in Task 1a and run all cells. Try `PL`, the country in Video 2.4.1: there income is hardly related to satisfaction in any variant. The comments under the tables and the answer key describe Italy only.
#
# **Limits**
#
# - **Refusals.** If people with very high or very low incomes refuse more often than others who are alike in everything we know, the data are MNAR and no variant is correct.
# - **Five copies.** Enough for practice. With more than a third of respondents incomplete, published work would use more.
# - **Scales treated as numbers.** Education, interest and income are ordered categories. The model treats each step as equally large.
# - **Filled-in values are not data about people.** Never report them or interpret them for individuals.
