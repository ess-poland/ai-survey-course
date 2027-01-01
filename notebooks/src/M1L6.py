"""Lab M1L6: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M1L6 — Naive and Design-Based Tests
#
# **Research problem.** Two questions:
#
# 1. Do women in Germany report more worry about climate change than men, and how large is the difference?
# 2. Do people in Poland born in 1989 or later trust other people and public institutions more, or less, than people born before 1989?
#
# You answer each question twice. The **naive** test behaves as if every respondent had been drawn independently from the whole population. The **design-based** test uses the weight and the way the sample was drawn. Comparing them shows what the sample design changes.
#
# **Estimated time:** 60 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** You need the file you saved in Lab M1L4 (`ess_clean.parquet`). If you skipped that lab, the file from Lab M1L2 (`ess_clean_step1.parquet`) is enough; the notebook finds it by itself.

# %% include how-to-work

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself. The written answers are examples: yours can be worded differently and still be correct.*

# %% course-config

# %% [markdown]
# ## Setup
#
# The next cells prepare storage and paths, record library versions, and open your data.
#
# The table is stored under the name `clean`. It has one row per respondent. Missing answers are empty (`NaN`).

# %% include setup

# %% include versions

# %% include data-clean

# %% include gap-check

# %% [markdown] task-1
# ## Task 1. The naive test
#
# ### 1a. Select the respondents
#
# Nothing to fill in. The question `wrclmch` asks how worried people are about climate change: 1 not at all, 2 not very, 3 somewhat, 4 very, 5 extremely worried. The variable `gndr` is 1 for men and 2 for women.
#
# What the cell does:
#
# 1. `clean[clean['cntry'] == COUNTRY]` keeps the rows of one country.
# 2. `dropna(subset=[...])` removes respondents with a missing answer to either question.
# 3. `men` and `women` are two smaller tables made from `d`.
#
# One group is missing by design: people who said earlier in the interview that climate change is not happening were not asked this question. In Germany this is about 0.2% of respondents.

# %% task-1
COUNTRY = 'DE'

d = clean[clean['cntry'] == COUNTRY].dropna(subset=['wrclmch', 'gndr']).copy()
men, women = d[d['gndr'] == 1], d[d['gndr'] == 2]
print('Respondents:', len(d), ' men:', len(men), ' women:', len(women))

# %% [markdown] task-1
# ### 1b. Run the test
#
# Nothing to fill in. This is the test that most tutorials show. It is used here as an example of an error.
#
# - `stats.ttest_ind(a, b, equal_var=False)` is Welch's t-test from the library `scipy`. It compares the means of two groups.
# - We put `women` first, so the difference is **women minus men**. A positive number means that women are more worried.
# - `naive_se` is the standard error of the difference: how much the difference would typically vary from sample to sample.
# - `p_text` is a small helper that writes very small p-values as `<0.001`.

# %% task-1
from scipy import stats

def p_text(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'

naive = stats.ttest_ind(women['wrclmch'], men['wrclmch'], equal_var=False)
naive_diff = women['wrclmch'].mean() - men['wrclmch'].mean()
naive_se = np.sqrt(women['wrclmch'].var() / len(women) + men['wrclmch'].var() / len(men))

print(f'Difference, women minus men: {naive_diff:.3f}')
print(f'Standard error:              {naive_se:.3f}')
print(f'p-value:                     {p_text(naive.pvalue)}')

# %% [markdown] task-1
# **How to read it.** The p-value answers one question: would a difference of this size be surprising if there were no difference in the population? It does not say whether the difference is large. And here it rests on a wrong assumption, because no weight and no information about the sample was used.

# %% [markdown] task-2
# ## Task 2. The design-based test
#
# ### 2a. Declare the sample design
#
# The library `samplics` needs to know three things about the sample. Each is stored in a column of your table. Choose the names from this list:
#
# | Column | What it holds |
# |---|---|
# | `idno` | number of the respondent |
# | `cntry` | country |
# | `dweight` | weight that corrects only for unequal chances of being selected |
# | `pweight` | weight for the size of the country's population; the same for everyone in a country |
# | `anweight` | analysis weight: corrects for selection and nonresponse, and includes population size |
# | `stratum` | part of the country from which the sample was drawn separately |
# | `psu` | primary sampling unit: the area, such as a municipality, in which respondents were selected |
#
# Fill in three gaps: `WEIGHT` is the column with the analysis weight, `STRATUM` the column with the strata, and `PSU` the column with the sampling units.
#
# An example with other data: if a table of schools kept its weight in a column called `w_school`, you would write `WEIGHT = 'w_school'`.
#
# <details><summary><b>Hint</b></summary>
#
# Copy the names from the first column of the table, without the backticks and with the quotation marks that are already there. The weight is the one the course uses for estimates about the population (Lesson 1.4).
#
# </details>

# %% task-2
WEIGHT = 'anweight'  #? WEIGHT = '___'  # FILL IN: the analysis weight
STRATUM = 'stratum'  #? STRATUM = '___'  # FILL IN: the column with the strata
PSU = 'psu'  #? PSU = '___'  # FILL IN: the column with the sampling units

# %% task-2 check
for gap, name in (('WEIGHT', WEIGHT), ('STRATUM', STRATUM), ('PSU', PSU)):
    assert name in d.columns, (
        f'{gap}: there is no column called "{name}". Copy the name from the table in 2a. '
        'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
assert WEIGHT in ('anweight', 'pspwght'), (
    f'WEIGHT: "{WEIGHT}" is not the analysis weight. It must correct for both selection and nonresponse. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
assert (STRATUM, PSU) == ('stratum', 'psu'), (
    f'You wrote STRATUM = "{STRATUM}" and PSU = "{PSU}". Strata are parts of the country; sampling units are the '
    'areas selected inside them. Correct the cell above, RUN THAT CELL, and only then run this one.')
print('Task 2a: the sample design is declared correctly.')
print('Strata:', d[STRATUM].nunique(), ' sampling units:', len(d[[STRATUM, PSU]].drop_duplicates()))

# %% [markdown] task-2
# ### 2b. Run the test
#
# Nothing to fill in. What the cell does:
#
# 1. `Ttest(...)` prepares a test of two separate groups of respondents. `compare(...)` runs it on your data with the three design columns.
# 2. `single_psu=SinglePSUEst.skip` is a safeguard. In some countries a stratum is left with one sampling unit after missing answers are removed, and the function would stop with an error (see the Data Annex).
# 3. `t.point_est` holds the two weighted means. They are looked up by the code of the group: `[2]` for women, `[1]` for men. `Ttest` itself subtracts the second group from the first, so it would report men minus women. We calculate **women minus men**, as in Task 1. Only the sign would change, not the size or the p-value.
# 4. `design_se` combines the standard errors of the two means into the standard error of the difference.

# %% task-2
from samplics.categorical import Ttest
from samplics.utils.types import SinglePSUEst

t = Ttest(samp_type='two-sample', paired=False)
t.compare(y=d['wrclmch'], group=d['gndr'], samp_weight=d[WEIGHT],
          stratum=d[STRATUM], psu=d[PSU], single_psu=SinglePSUEst.skip)

design_diff = t.point_est[2] - t.point_est[1]
design_se = np.sqrt(t.stderror[1] ** 2 + t.stderror[2] ** 2)
design_p = t.stats['p_value_uneq_variance']['not_equal']

pd.DataFrame({'difference': [naive_diff, design_diff],
              'standard error': [naive_se, design_se],
              'p-value': [p_text(naive.pvalue), p_text(design_p)]},
             index=['naive', 'design-based']).round(3)

# %% [markdown] task-2
# **How to read it.** Two things changed:
#
# - **The difference**, because the weight gives some respondents more influence than others.
# - **The standard error**, because people who live in the same area resemble each other, and because unequal weights make the sample less informative.
#
# In the ESS the design-based standard error is usually the larger one, by an amount that depends on the country.
#
# **A limit of this test.** `Ttest` treats the two groups as independent samples, although men and women were selected in the same areas. In most countries this changes the standard error only slightly, but there are exceptions (see the Data Annex).
#
# Compare the two rows. Did the sample design change the conclusion, or only its precision? Answer in one or two sentences.

# %% [markdown] task-2 student
# *Your answer:*

# %% [markdown] task-2 solution
# **Answer.** Only its precision. The difference is clear in both rows, 0.21 and 0.25 points. But the design-based standard error (0.068) is almost twice the naive one (0.037), so the naive test made the result look far more certain than it is.

# %% [markdown] task-3
# ## Task 3. How large is the difference?
#
# ### 3a. Cohen's d
#
# Cohen's d says how large a difference is compared with how much people differ in general:
#
# **Cohen's d = difference between the two means / standard deviation**
#
# A d of 0.5 means that the groups are half a standard deviation apart. The cell below already calculates the standard deviation, with the weight, and calls it `pooled_sd`. You only decide which difference to divide. You have calculated two:
#
# | Name | What it is |
# |---|---|
# | `naive_diff` | women minus men **without** the weight (Task 1b) |
# | `design_diff` | women minus men **with** the weight (Task 2b) |
#
# The result should describe the population of Germany, not only the people who were interviewed. Which of the two differences do you need? Write its name in the gap, without quotation marks, and keep the rest of the line.
#
# After every change run this cell first, and then the check cell below it. Otherwise Python still remembers the previous result.
#
# <details><summary><b>Hint</b></summary>
#
# Results about a population need the weight. The line will look like this, with one of the two names in place of the dots: `cohens_d = ... / pooled_sd`.
#
# </details>

# %% task-3
def weighted_var(x, w):
    m = np.average(x, weights=w)
    return np.average((x - m) ** 2, weights=w)

pooled_sd = np.sqrt((weighted_var(men['wrclmch'], men[WEIGHT])
                     + weighted_var(women['wrclmch'], women[WEIGHT])) / 2)
cohens_d = design_diff / pooled_sd  #? cohens_d = ___ / pooled_sd  # FILL IN: naive_diff or design_diff

print(f'Standard deviation: {pooled_sd:.2f}')
print(f"Cohen's d:          {cohens_d:.2f}")

# %% task-3 check
print(f'Python now remembers: cohens_d = {cohens_d:.3f}')
fix = 'Correct the line in the cell above, RUN THAT CELL, and only then run this one.'
assert not np.isnan(design_diff), 'design_diff is empty. Run the cells of Task 2 again, from 2a down to here.'
assert not np.isclose(cohens_d, design_diff), f'The division is missing. The line must end with "/ pooled_sd". {fix}'
assert not np.isclose(cohens_d, naive_diff / pooled_sd), (
    f'This is the result without the weight. To describe the population, use design_diff. {fix}')
assert abs(cohens_d - design_diff / pooled_sd) < 0.006, (
    f'The expected line is: cohens_d = design_diff / pooled_sd. {fix}')
print("Task 3a: Cohen's d is correct.")

# %% [markdown] task-3
# Labels are often attached to d: 0.2 small, 0.5 medium, 0.8 large. They are a starting point, not an interpretation. A reader understands the result better in points of the scale, next to a difference they can picture. The next cell calculates the weighted mean worry in every country of your file and prints the lowest and the highest.

# %% task-3
valid = clean.dropna(subset=['wrclmch'])
country_mean = {c: np.average(g['wrclmch'], weights=g['anweight']) for c, g in valid.groupby('cntry')}
country_mean = pd.Series(country_mean).sort_values()
print(f'Lowest mean:  {country_mean.index[0]} {country_mean.iloc[0]:.2f}')
print(f'Highest mean: {country_mean.index[-1]} {country_mean.iloc[-1]:.2f}')
print(f'Gap between women and men in {COUNTRY}: {design_diff:.2f} points on a scale from 1 to 5')

# %% [markdown] task-3
# ### 3b. The design effect
#
# Nothing to fill in. The **design effect** (DEFF) compares two variances of the same mean: the one under the real sample design, and the one a simple random sample of the same size would give. Dividing the number of respondents by DEFF gives the **effective sample size**.
#
# `TaylorEstimator` calculates the weighted mean with its design-based standard error. `se_srs` is the standard error under simple random sampling.

# %% task-3
from samplics.estimation import TaylorEstimator
from samplics.utils.types import PopParam

est = TaylorEstimator(PopParam.mean)
est.estimate(y=d['wrclmch'], samp_weight=d[WEIGHT], stratum=d[STRATUM], psu=d[PSU],
             single_psu=SinglePSUEst.skip)
se_srs = d['wrclmch'].std() / np.sqrt(len(d))
deff = (est.stderror / se_srs) ** 2
n_eff = len(d) / deff
print(f'Mean worry: {est.point_est:.2f}')
print(f'DEFF: {deff:.2f}')
print(f'Respondents: {len(d)}, effective sample size: {n_eff:.0f}')

# %% [markdown] task-3
# **How to read it.** DEFF belongs to one estimate: this variable, in this country, in this round. Another variable in the same sample has a different one.
#
# ### 3c. One function for both tests, and a second look at the answers
#
# You will need the same two tests several more times, so the next cell puts them into a function called `compare`. Nothing to fill in, and you do not need to follow every line. You tell the function which table, which outcome, which grouping variable, and which two groups. It returns the difference **first group minus second group**, with the standard error, the 95% confidence interval and the p-value, once naive and once design-based, and Cohen's d.
#
# The function is then used for a check. `wrclmch` has only five ordered answers, and a mean treats the steps between them as equal. That is an assumption. So we also compare something that does not need it: the percentage who are very or extremely worried (answers 4 and 5).

# %% task-3
def compare(data, outcome, group, first, second):
    """Difference between two groups (first minus second): a naive and a design-based test."""
    v = data.dropna(subset=[outcome, group])
    a, b = v[v[group] == first], v[v[group] == second]
    simple = stats.ttest_ind(a[outcome], b[outcome], equal_var=False)
    low, high = simple.confidence_interval()

    test = Ttest(samp_type='two-sample', paired=False)
    test.compare(y=v[outcome], group=v[group], samp_weight=v[WEIGHT],
                 stratum=v[STRATUM], psu=v[PSU], single_psu=SinglePSUEst.skip)
    diff = test.point_est[first] - test.point_est[second]
    se = np.sqrt(test.stderror[first] ** 2 + test.stderror[second] ** 2)
    margin = stats.t.ppf(0.975, test.stats['df_uneq_variance']) * se
    sd = np.sqrt((weighted_var(a[outcome], a[WEIGHT]) + weighted_var(b[outcome], b[WEIGHT])) / 2)

    return pd.DataFrame(
        {'difference': [a[outcome].mean() - b[outcome].mean(), diff],
         'SE': [np.sqrt(a[outcome].var() / len(a) + b[outcome].var() / len(b)), se],
         'CI low': [low, diff - margin], 'CI high': [high, diff + margin],
         'p': [simple.pvalue, test.stats['p_value_uneq_variance']['not_equal']],
         'd': [np.nan, diff / sd], 'n': len(v)},
        index=['naive', 'design-based'])

climate = compare(d, 'wrclmch', 'gndr', first=2, second=1)
assert np.isclose(climate.loc['design-based', 'difference'], design_diff)   # the same result as in Task 2

d['worried'] = 100 * (d['wrclmch'] >= 4)          # 100 = very or extremely worried, 0 = less worried
for name, g in (('Men', d[d['gndr'] == 1]), ('Women', d[d['gndr'] == 2])):
    print(f"{name}: {np.average(g['worried'], weights=g[WEIGHT]):.1f}% very or extremely worried")
compare(d, 'worried', 'gndr', first=2, second=1).drop(columns='d').round(3)

# %% [markdown] task-3
# The difference in the last table is in **percentage points**. In this and the following tables a p-value shown as `0.000` is not zero: it is smaller than 0.0005.
#
# If the difference points in the same direction as the difference in means, the conclusion does not depend on treating the five answers as equal steps.
#
# ### 3d. Optional: a country where the decision changes
#
# Nothing to fill in. Run the cell and compare the two p-values for Hungary with the usual limit of 0.05. Then look at the difference itself.

# %% task-3
hungary = compare(clean[clean['cntry'] == 'HU'], 'wrclmch', 'gndr', first=2, second=1)
hungary.round(3)

# %% [markdown] task-3
# In Hungary the naive test reports a significant difference and the design-based test does not. This is not the discovery that women and men are equally worried. The estimate is almost the same in both rows, about a tenth of a point, and it would be very small even if it were certain. What changed is how much the data can tell.

# %% [markdown] task-4
# ## Task 4. Two birth cohorts in Poland
#
# ### 4a. Create the cohorts
#
# A **cohort** is a group of people born in the same period. People born in 1989 or later grew up after the end of communist rule in Poland. The variable `yrbrn` holds the year of birth.
#
# What the cell does:
#
# 1. It keeps Polish respondents whose year of birth is known. This comes first for a reason: in the next step a missing year would count as "not 1989 or later", and the person would land in the older cohort by mistake.
# 2. `np.where(condition, x, y)` gives each respondent the label `x` if the condition is true and `y` if it is not. The sign `>=` means "greater than or equal to".
#
# Fill in one gap: the **first** year of birth that belongs to the younger cohort.
#
# <details><summary><b>Hint</b></summary>
#
# The younger cohort is "born in 1989 or later". Is somebody born in 1989 in it? Write the year as a number, without quotation marks.
#
# </details>

# %% task-4
YOUNGER, OLDER = 'born 1989 or later', 'born before 1989'
FIRST_YEAR = 1989  #? FIRST_YEAR = ___  # FILL IN: a year

pl = clean[clean['cntry'] == 'PL'].dropna(subset=['yrbrn']).copy()
pl['cohort'] = np.where(pl['yrbrn'] >= FIRST_YEAR, YOUNGER, OLDER)
pl.groupby('cohort')['yrbrn'].agg(['min', 'max', 'count'])

# %% task-4 check
assert FIRST_YEAR == 1989, (
    f'The younger cohort now starts with the year {FIRST_YEAR}. Read its name again: "{YOUNGER}". '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print('Task 4a: the cohorts are correct.')

# %% [markdown] task-4
# ### 4b. Eight tests
#
# Nothing to fill in. You compare the two cohorts on eight questions, each answered from 0 to 10. Three are about trust in other people, and five about trust in public institutions of the country. A higher number means more trust.
#
# The cell runs `compare` once for each question and collects the results. The difference is **younger minus older**: a positive number means that the younger cohort trusts more.

# %% task-4
ITEMS = {'ppltrst': 'most people can be trusted',
         'pplfair': 'most people try to be fair',
         'pplhlp': 'people mostly try to be helpful',
         'trstprl': 'parliament',
         'trstlgl': 'legal system',
         'trstplc': 'police',
         'trstplt': 'politicians',
         'trstprt': 'political parties'}

both = pd.concat({label: compare(pl, item, 'cohort', first=YOUNGER, second=OLDER)
                  for item, label in ITEMS.items()})
cohorts = both.xs('design-based', level=1).copy()   # the design-based rows only
cohorts.round(3)

# %% [markdown] task-4
# **How to read it.** Look first at the column `difference`, then at the interval. An interval from `CI low` to `CI high` that contains zero means that the data do not show in which direction the cohorts differ, if at all.
#
# Do not pick out the small p-values yet. You have run eight tests.

# %% [markdown] task-5
# ## Task 5. Correct for the number of tests
#
# With eight tests at the 5% level, the chance of at least one false alarm is much higher than 5%, even if the cohorts do not differ at all. A correction takes this into account. It replaces each p-value by an **adjusted** one, which you compare with 0.05 as usual.
#
# All eight tests belong to the **family**. You may not leave out the questions that "did not work": the correction would then be wrong.
#
# Choose the method. Here the eight tests are an exploratory screen: you want to know which questions deserve a closer look, and you accept that a small share of the findings may be false. Write one of these names in the gap:
#
# | Name | Method | What it controls |
# |---|---|---|
# | `bonferroni` | Bonferroni | the chance of even one false alarm; the strictest |
# | `holm` | Holm | the same, but it misses fewer real differences |
# | `fdr_bh` | Benjamini–Hochberg | the expected share of false alarms among the findings |
#
# <details><summary><b>Hint</b></summary>
#
# Look for the words "share of false" in the description of the purpose and in the last column of the table. Video 1.6.4 discusses the choice.
#
# </details>

# %% task-5
from statsmodels.stats.multitest import multipletests

METHOD = 'fdr_bh'  #? METHOD = '___'  # FILL IN: a name from the table
assert METHOD in ('bonferroni', 'holm', 'fdr_bh'), (
    f'There is no method called "{METHOD}". Copy a name from the first column of the table, then run this cell again.')

cohorts['p adjusted'] = multipletests(cohorts['p'], method=METHOD)[1]
cohorts['p Holm'] = multipletests(cohorts['p'], method='holm')[1]      # for comparison
print('Number of tests:', len(cohorts))
print('Below 0.05 without correction:', (cohorts['p'] < 0.05).sum())
print('Below 0.05 after correction:  ', (cohorts['p adjusted'] < 0.05).sum())
cohorts[['difference', 'p', 'p adjusted', 'p Holm']].sort_values('p').round(3)

# %% task-5 check
assert METHOD == 'fdr_bh', (
    f'"{METHOD}" controls the chance of even one false alarm. That suits a few tests planned in advance, but it is '
    'stricter than a screen needs. Choose the method that controls the share of false alarms. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
assert len(cohorts) == len(ITEMS) and (cohorts['p adjusted'] >= cohorts['p'] - 1e-12).all(), (
    'The table does not hold all eight tests. Run the cells of Tasks 4b and 5 again, in this order.')
print('Task 5: the correction matches the purpose.')

# %% [markdown] task-5
# **How to read it.** Adjusted p-values are never smaller than the original ones, and those from Holm are never smaller than those from Benjamini–Hochberg. If a result stays below 0.05 in all columns, it does not depend on the choice of the method.

# %% [markdown] task-6
# ## Task 6. Summary and conclusions
#
# ### 6a. The table
#
# Nothing to fill in. The cell puts the results of both questions into one table, naive and design-based side by side, and saves it in the folder `outputs`.

# %% task-6
summary = pd.concat({f'Worry about climate change, women minus men ({COUNTRY})': climate,
                     **{f'Trust: {label}, younger minus older (PL)': both.loc[label] for label in ITEMS.values()}})
summary.index.names = ['comparison', 'test']
summary.to_csv(OUT / 'm1l6_tests.csv')
print(f'DEFF of mean worry in {COUNTRY}: {deff:.2f}; effective sample size: {n_eff:.0f} of {len(d)}')
print('Saved:', OUT / 'm1l6_tests.csv')
summary.round(3)

# %% [markdown] task-6
# ### 6b. Three sentences
#
# Write three sentences for a reader who has not seen this notebook:
#
# 1. **Worry about climate change in Germany.** Give the difference in scale points with its interval, and say whether it is large or small compared with something the reader knows.
# 2. **Cohorts in Poland.** Say which questions differ after the correction, in which direction and by how much, which do not, and how many tests you ran.
# 3. **Naive and design-based.** Say what would have been wrong if you had reported only the naive tests.

# %% [markdown] task-6 student
# *Your answer:*
#
# 1.
# 2.
# 3.

# %% [markdown] task-6 solution
# **Example.**
#
# 1. On a scale from 1 to 5, women in Germany are on average 0.25 points more worried about climate change than men (95% confidence interval 0.12 to 0.39). This is a small difference (d = 0.27), about a third of the distance between the least and the most worried country.
# 2. In eight tests corrected with the Benjamini–Hochberg method, the younger cohort in Poland trusts politicians less (by 0.44 points on a scale from 0 to 10) and the legal system more (by 0.41 points) than the older one. For the other six questions, including all three about trust in other people, the data do not show a difference.
# 3. The naive test for Germany gives a standard error of 0.037 instead of 0.068, and a difference of 0.21 instead of 0.25. It would have presented a less accurate estimate as if it were much more certain. In Poland the naive and design-based results are close, but nobody can know that before calculating both.

# %% [markdown] task-6
# Python cannot judge your sentences. Check them yourself:
#
# - [ ] Does sentence 1 give the size of the difference, and not only "significant"?
# - [ ] Does sentence 2 mention the number of tests and the correction?
# - [ ] Do you avoid writing "there is no difference"? A p-value above 0.05 means that the data do not show one.
# - [ ] Do you avoid writing that being born later **causes** a difference in trust?
# - [ ] Do the numbers agree with the table?

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).

# %% completion
assert (OUT / 'm1l6_tests.csv').exists(), 'The summary table is not saved. Run the cell in Task 6a.'
assert len(summary) == 2 * (1 + len(ITEMS)), (
    'The summary table is incomplete. Restart the runtime and run all cells.')
print('Lab M1L6 is complete.')

# %% [markdown] completion
# **What to take from this lab.** You can use `compare` for any two groups in one country: change the table, the outcome, the grouping variable and the two groups. Report the design-based row, with the effect size and a sentence about what it means.
#
# **Limits**
#
# - **Cohort or age?** The younger cohort is also younger in age. With data from one round you cannot tell whether a difference comes from the generation or from the stage of life.
# - **Who was asked.** Worry about climate change describes people who did not say that climate change is not happening. The question is not part of every ESS round.
# - **Two groups, one country.** For several countries or several explanatory variables at once you need a regression model (Module 2).
