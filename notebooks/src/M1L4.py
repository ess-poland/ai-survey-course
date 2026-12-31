"""Lab M1L4: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M1L4 — A Clean Dataset and a Replication
#
# **Research problem.** Is trust in the legal system related to education, and does the relationship look the same in different countries? To answer, you need a clean analysis file and a correct weighted mean. To trust your own work, you will also reproduce a figure that the ESS team has published.
#
# **Estimated time:** 75 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** This lab uses the file `ess_clean_step1.parquet`, which you saved at the end of Lab M1L2.

# %% include how-to-work

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself.*

# %% course-config

# %% [markdown]
# ## Setup
#
# The next cells are the same in every lab. The first prepares storage and paths, the second records library versions, and the third opens the file from Lab M1L2.
#
# The table is stored under the name `clean`. It has one row per respondent. Missing answers are empty (`NaN`), and columns that end in `_miss` give the reason.

# %% include setup

# %% include versions

# %% include data-step1

# %% include gap-check

# %% [markdown] task-1
# ## Task 1. Derived variables
#
# A **recode** makes a new variable from an old one. Three rules apply throughout the course: give the new variable a new name, never overwrite the original, and check every recode with a table of old values against new ones.
#
# ### 1a. Education in three levels: `edu3`
#
# The variable `eisced` records the highest level of education on a scale harmonised between countries:
#
# | Code | Level |
# |---|---|
# | 1 | Less than lower secondary |
# | 2 | Lower secondary |
# | 3 | Upper secondary, lower tier |
# | 4 | Upper secondary, upper tier |
# | 5 | Advanced vocational, below a degree |
# | 6 | Lower tertiary (bachelor's level) |
# | 7 | Higher tertiary (master's level and above) |
# | 55 | Other |
#
# The course uses three groups: *lower* (up to lower secondary), *medium* (upper secondary), and *higher* (everything above upper secondary). Fill in the codes of the *higher* group.
#
# What the cell does:
#
# 1. `edu_map` is a dictionary: on the left the old code, on the right the new category.
# 2. `map` looks up each respondent's code in the dictionary. A code that is not there, such as 55, becomes missing.
# 3. `pd.Categorical(..., ordered=True)` tells `pandas` that the categories have an order: lower, medium, higher.
#
# <details><summary><b>Hint</b></summary>
#
# Look for the rows of the table that come after "Upper secondary". There are three. Write their codes as numbers, one in each gap, without quotation marks: `4`, not `'4'`.
#
# </details>

# %% task-1
import numpy as np

edu_map = {1: 'lower', 2: 'lower',
           3: 'medium', 4: 'medium',
           5: 'higher', 6: 'higher', 7: 'higher'}  #? ___: 'higher', ___: 'higher', ___: 'higher'}  # FILL IN: three codes
clean['edu3'] = pd.Categorical(clean['eisced'].map(edu_map),
                               categories=['lower', 'medium', 'higher'], ordered=True)

# %% [markdown] task-1
# Now the check: a table with old codes in rows and new categories in columns. Each cell counts respondents. In every row, all respondents should be in one column only.
#
# `astype(object)` and `fillna('missing')` are there only so that missing values are visible in the table. The columns appear in alphabetical order.

# %% task-1
def check_recode(old, new):
    """Old values against new values, with missing values shown."""
    return pd.crosstab(clean[old].astype(object).fillna('missing'),
                       clean[new].astype(object).fillna('missing'))

check_recode('eisced', 'edu3')

# %% task-1 check
for code, level in {1: 'lower', 2: 'lower', 3: 'medium', 4: 'medium', 5: 'higher', 6: 'higher', 7: 'higher'}.items():
    found = set(clean.loc[clean['eisced'] == code, 'edu3'].astype(object).dropna())
    assert found == {level}, (
        f'Code {code} should be in the group "{level}". Go back to the cell that defines edu_map and check the codes: '
        'they must be numbers without quotation marks. Run that cell again, and then run this one.')
assert clean.loc[clean['eisced'] == 55, 'edu3'].isna().all(), 'Code 55 (other) should become missing.'
print('Task 1a: edu3 is correct.')

# %% [markdown] task-1
# ### 1b. Reported voting: `vote_bin`
#
# On `vote`, 1 means "yes", 2 means "no", and 3 means "not eligible to vote". You want a variable with the value 1 for people who report having voted and 0 for people who could have voted but did not.
#
# What should happen to people who were not eligible? Fill in `1`, `0`, or `np.nan` (missing).
#
# <details><summary><b>Hint</b></summary>
#
# If you wrote 0, a person who had no right to vote would count as someone who chose not to vote, and the share of voters would come out too low.
#
# </details>

# %% task-1
vote_map = {1: 1, 2: 0, 3: np.nan}  #? vote_map = {1: 1, 2: 0, 3: ___}  # FILL IN: 1, 0 or np.nan
clean['vote_bin'] = clean['vote'].map(vote_map)

check_recode('vote', 'vote_bin')

# %% task-1 check
assert clean.loc[clean['vote'] == 3, 'vote_bin'].isna().all(), (
    'People who were not eligible (code 3) should be missing in vote_bin. Go back to the cell that defines '
    'vote_map, correct it, run it again, and then run this one.')
assert set(clean['vote_bin'].dropna()) == {0, 1}, 'vote_bin should contain only 0 and 1.'
print('Task 1b: vote_bin is correct.')

# %% [markdown] task-1
# ### 1c. Age groups and trust bands
#
# Nothing to fill in here. `pd.cut` divides a numerical variable at boundaries you choose. `bins` lists the boundaries: each group starts just above one boundary and ends at the next, so `[14, 29, ...]` gives the group 15 to 29. `labels` names the groups.
#
# After you run the cell, compare the smallest and largest value in each group with its label.

# %% task-1
clean['agegroup'] = pd.cut(clean['agea'], bins=[14, 29, 49, 69, 120],
                           labels=['15-29', '30-49', '50-69', '70+'])
clean['trstlgl3'] = pd.cut(clean['trstlgl'], bins=[-1, 3, 6, 10],
                           labels=['low (0-3)', 'medium (4-6)', 'high (7-10)'])

print(clean.groupby('agegroup', observed=True)['agea'].agg(['min', 'max', 'count']))
print(clean.groupby('trstlgl3', observed=True)['trstlgl'].agg(['min', 'max', 'count']))

# %% [markdown] task-1
# ### 1d. A reversed scale: `imsmetn_r`
#
# `imsmetn` asks how many immigrants of the same ethnic group as the majority should be allowed to come: 1 "allow many", 2 "some", 3 "a few", 4 "none". A high number means a restrictive view. You want a version in which a high number means a more open view, so 1 has to become 4, 2 has to become 3, and so on.
#
# To reverse a scale, subtract each value from a fixed number. Which number?
#
# <details><summary><b>Hint</b></summary>
#
# The number is the lowest value of the scale plus the highest value. Here the lowest is 1 and the highest is 4. With the right number, every row of this table works:
#
# | Old value | Number − old value |
# |---|---|
# | 1 | 4 |
# | 2 | 3 |
# | 3 | 2 |
# | 4 | 1 |
#
# A common mistake is to subtract from the highest value alone. The new scale would then run from 0 to 3, and 0 is not an answer to this question.
#
# </details>

# %% task-1
clean['imsmetn_r'] = 5 - clean['imsmetn']  #? clean['imsmetn_r'] = ___ - clean['imsmetn']  # FILL IN: one number

check_recode('imsmetn', 'imsmetn_r')

# %% task-1 check
low, high = clean['imsmetn_r'].min(), clean['imsmetn_r'].max()
assert (clean['imsmetn'] + clean['imsmetn_r']).dropna().eq(5).all() and (low, high) == (1, 4), (
    f'The scale is not reversed correctly: it now runs from {low:g} to {high:g} and should run from 1 to 4. '
    'The number is the lowest value plus the highest value. Go back to the cell above, correct the number, '
    'run it again, and then run this one.')
print('Task 1d: imsmetn_r is correct.')

# %% [markdown] task-1 student
# Describe the reversed variable in one line, so that a reader knows what a high value means.
#
# *Your answer:* `imsmetn_r`: 1 means ... and 4 means ...

# %% [markdown] task-1 solution
# **Answer.** `imsmetn_r`: 1 means "allow none" and 4 means "allow many"; a higher value means a more open view.

# %% [markdown] task-2
# ## Task 2. A weighted mean you can trust
#
# The ordinary mean counts every respondent equally. A weighted mean lets some respondents count more than others, so that the sample represents the population. It is calculated in two steps: multiply each value by its weight and add up the results; then divide by the sum of the weights.
#
# In the function below, `x` is the variable and `w` the weight. `ok` marks the respondents for whom both are present, and `[ok]` keeps only them. Fill in the two gaps: one is `x`, the other is `w`.
#
# <details><summary><b>Hint</b></summary>
#
# The part before `/` is "weight times value": the weight `w` is already there, so the value is missing. The part after `/` is "the sum of the weights".
#
# </details>
#
# Running this cell prints nothing: it only defines the function.

# %% task-2
def weighted_mean(x, w):
    """Weighted mean of x with weights w, ignoring missing x."""
    ok = x.notna() & w.notna()
    return np.sum(w[ok] * x[ok]) / np.sum(w[ok])  #? return np.sum(w[ok] * ___[ok]) / np.sum(___[ok])  # FILL IN: one gap is x, the other is w

# %% [markdown] task-2
# Would you notice if this function were wrong? On thousands of respondents any result looks plausible. So first test it on four values for which you can work out the answer by hand:
#
# | value | 2 | 4 | 6 | missing |
# |---|---|---|---|---|
# | weight | 1 | 1 | 2 | 5 |
#
# (1 × 2 + 1 × 4 + 2 × 6) / (1 + 1 + 2) = 18 / 4 = **4.5**. The last weight must not count, because its value is missing.
#
# The second test compares your function with `DescrStatsW`, a ready-made tool from the `statsmodels` library, on the real variable. `np.isclose` allows for tiny rounding differences.

# %% task-2 check
from statsmodels.stats.weightstats import DescrStatsW

test_x, test_w = pd.Series([2, 4, 6, np.nan]), pd.Series([1, 1, 2, 5])
try:
    test_result = weighted_mean(test_x, test_w)
except Exception:
    test_result = 'an error'
assert test_result != 'an error' and np.isclose(test_result, 4.5), (
    f'Your function gives {test_result} instead of 4.5. Go back to the cell that defines '
    'weighted_mean, check the gaps, run it again, and then run this one.')

ok = clean['trstlgl'].notna()
library = DescrStatsW(clean.loc[ok, 'trstlgl'], weights=clean.loc[ok, 'anweight']).mean
assert np.isclose(weighted_mean(clean['trstlgl'], clean['anweight']), library)
print('Task 2: your function agrees with the hand calculation and with the library.')

# %% [markdown] task-3
# ## Task 3. Education and trust in one country
#
# Start with Poland. A **cross-tabulation** shows how two variables go together: here education in rows and trust in the legal system in columns.
#
# First look at the number of respondents in each cell. Percentages based on very few people are not reliable.

# %% task-3
COUNTRY = 'PL'
c = clean[clean['cntry'] == COUNTRY]

pd.crosstab(c['edu3'], c['trstlgl3'])

# %% [markdown] task-3
# Now the weighted table in percentages. `values` and `aggfunc='sum'` add up the weights in each cell instead of counting respondents. `normalize` decides what adds up to 100 per cent:
#
# - `'index'`: each **row** adds up to 100. You read: of people with higher education, this share has high trust.
# - `'columns'`: each **column** adds up to 100. You read: of people with high trust, this share has higher education.
#
# The research question treats education as the variable that may explain trust. Which option lets you compare trust between levels of education?
#
# <details><summary><b>Hint</b></summary>
#
# Percentages are computed within the groups you want to compare. You want to compare levels of education, and they are in the rows.
#
# </details>

# %% task-3
row_pct = pd.crosstab(c['edu3'], c['trstlgl3'], values=c['anweight'],
                      aggfunc='sum', normalize='index') * 100  #? aggfunc='sum', normalize='___') * 100  # FILL IN: index or columns
row_pct.assign(total=row_pct.sum(axis=1)).round(1)

# %% task-3 check
assert np.allclose(row_pct.sum(axis=1), 100), (
    'Each level of education should add up to 100 per cent. Go back to the cell above, correct normalize, '
    'run it again, and then run this one.')
print('Task 3: each row adds up to 100 per cent.')

# %% [markdown] task-3
# To read the table, take the column "high (7-10)" and compare its three rows. These are weighted estimates for the population of the country, without a measure of uncertainty; that comes in Lesson 1.6.

# %% [markdown] task-4
# ## Task 4. How strong is the relationship?
#
# Two measures summarise the table in one number each.
#
# - **Cramér's V** runs from 0 (no association) to 1 (perfect association). It ignores the order of the categories, so it has no direction.
# - **Gamma** runs from −1 to 1 and uses the order. It compares pairs of respondents. A positive value means that the person with more education tends to have more trust; a negative value means the opposite.
#
# Gamma is not in the standard libraries, so the function from Reading R1.4 is given below. You do not need to follow every line. For each cell of the table it counts the pairs that are ordered the same way on both variables (`concordant`) and the opposite way (`discordant`).
#
# The function `associations` first rescales the weighted table so that it adds up to the number of respondents. The weights then change the proportions, but not the size of the sample.
#
# Nothing to fill in: run the cell.

# %% task-4
from scipy.stats.contingency import association

def goodman_kruskal_gamma(table):
    """Gamma from a two-way table (rows and columns ordered low to high)."""
    t = np.asarray(table, dtype=float)
    concordant = discordant = 0.0
    rows, cols = t.shape
    for i in range(rows):
        for j in range(cols):
            concordant += t[i, j] * t[i + 1:, j + 1:].sum()
            discordant += t[i, j] * t[i + 1:, :j].sum()
    return (concordant - discordant) / (concordant + discordant)

def associations(data):
    """Cramér's V and gamma for edu3 by trstlgl3, weighted."""
    counts = pd.crosstab(data['edu3'], data['trstlgl3'], values=data['anweight'], aggfunc='sum').fillna(0)
    n_valid = data.dropna(subset=['edu3', 'trstlgl3']).shape[0]
    scaled = counts / counts.values.sum() * n_valid
    v = association(scaled.round().astype(int).values, method='cramer')   # needs whole numbers
    return v, goodman_kruskal_gamma(scaled)

v, gamma = associations(c)
print(f"{COUNTRY}: Cramér's V = {v:.2f}, gamma = {gamma:.2f}")

# %% [markdown] task-4
# Is Poland typical? The next cell repeats the analysis for three countries. The `for` loop runs the same lines once for each country and collects the results in one table. The first three columns give the percentage with high trust at each level of education.

# %% task-4
COUNTRIES = [code for code in ['PL', 'DE', 'NO'] if code in set(clean['cntry'])]   # Poland, Germany, Norway

results = {}
for country in COUNTRIES:
    data = clean[clean['cntry'] == country]
    pct = pd.crosstab(data['edu3'], data['trstlgl3'], values=data['anweight'],
                      aggfunc='sum', normalize='index') * 100
    v, gamma = associations(data)
    results[country] = {**pct['high (7-10)'].round(1).to_dict(), "Cramér's V": round(v, 2), 'gamma': round(gamma, 2)}

pd.DataFrame(results).T

# %% [markdown] task-4 student
# Answer the research question in two or three sentences:
#
# 1. In which direction does trust change with education, and is the relationship equally strong in the three countries?
# 2. Does the table show that education causes trust?
#
# *Your answer:*

# %% [markdown] task-4 solution
# **Answer.** In all three countries people with higher education more often report high trust in the legal system. The relationship is very weak in Poland and stronger, though still moderate, in Germany and Norway. In Norway trust rises at each step; in Germany only the group with higher education stands out. The table shows an association, not a cause: other differences between the groups, such as age or income, may lie behind it. The comparison also has no measure of uncertainty yet. In some other ESS countries the direction is reversed.

# %% [markdown] task-5
# ## Task 5. Reproduce a published figure
#
# So far you have checked your function. Now check the whole path, from the downloaded file to the result. The ESS director has published mean levels of political trust by country. For trust in the national parliament in Norway the published value is **6.5** (R. Fitzgerald, "Political trust in the European Social Survey", 2024; details in the Data Annex).
#
# Under the charts the source says: *"Post-stratification weights including design weights applied."* Choose the weight that fits this description:
#
# | Variable | Weight |
# |---|---|
# | `dweight` | design weight only |
# | `pspwght` | post-stratification weight, which includes the design weight |
# | `pweight` | population size weight |
#
# <details><summary><b>Hint</b></summary>
#
# The description names two corrections: for the sample design and for differences between the sample and the population. Only one row of the table contains both. Write its name between the quotation marks.
#
# </details>

# %% task-5
REFERENCE_COUNTRY, REFERENCE_VARIABLE = 'NO', 'trstprl'   # from the Data Annex
REFERENCE_VALUE = 6.5                                     # from the Data Annex; published with one decimal

if REFERENCE_COUNTRY in set(clean['cntry']):
    r = clean[clean['cntry'] == REFERENCE_COUNTRY]
else:
    r = clean                                             # synthetic data: no such country
my_value = weighted_mean(r[REFERENCE_VARIABLE], r['pspwght'])  #? my_value = weighted_mean(r[REFERENCE_VARIABLE], r['___'])  # FILL IN: name of the weight

print(f'Published:           {REFERENCE_VALUE}')
print(f'Your weighted mean:  {my_value:.2f}')
print(f'Without weights:     {r[REFERENCE_VARIABLE].mean():.2f}')

# %% task-5 check
if DATA_SOURCE == 'synthetic':
    print('Task 5: skipped. Synthetic data cannot reproduce a published figure.')
else:
    assert round(my_value, 1) == REFERENCE_VALUE, (
        f'Your value is {my_value:.2f}; the published value is {REFERENCE_VALUE}. Check in this order: the weight in the '
        'cell above; missing-value codes (the maximum of trstprl must be 10); the function weighted_mean; '
        'the round of your ESS file (see the Data Annex).')
    print('Task 5: you have reproduced the published figure.')

# %% [markdown] task-5
# Compare the three printed values. Without weights the result rounds to a different number, so agreement with the published figure confirms that you read the file, removed the missing-value codes, and weighted the data correctly.
#
# **Limits.** One reproduced figure does not prove that everything is right. It says nothing about `edu3` or `vote_bin`, because the figure does not use them; those you checked with tables in Task 1. Within one country `pspwght` and `anweight` give the same mean. The difference matters when you combine countries: then use `anweight`.

# %% [markdown] task-6
# ## Task 6. Save the analysis file
#
# The new file contains all original variables and the five new ones. The remaining labs of Modules 1 and 2 start from it.

# %% task-6
clean.to_parquet(CLEAN / 'ess_clean.parquet')
print('Saved:', CLEAN / 'ess_clean.parquet')

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).

# %% completion
saved = pd.read_parquet(CLEAN / 'ess_clean.parquet')
before = pd.read_parquet(STEP1)
assert len(saved) == len(before), 'The number of respondents changed.'
for var in ['edu3', 'vote_bin', 'agegroup', 'trstlgl3', 'imsmetn_r']:
    assert var in saved, f'{var} is missing from the saved file. Run Task 1 again.'
assert saved[before.columns].equals(before), 'An original variable was changed. Recodes must go into new variables.'
assert list(saved['edu3'].cat.categories) == ['lower', 'medium', 'higher'], 'edu3 has lost the order of its categories.'
print('Lab M1L4 is complete.')
