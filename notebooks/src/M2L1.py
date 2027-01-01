"""Lab M2L1: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M2L1 — Two Regression Models on Weighted Data
#
# **Research problem.** Two questions:
#
# 1. Who reports having voted? You fit a **logistic** model for one country, Poland.
# 2. What goes with satisfaction with democracy? You fit a **linear** model for all countries in your file.
#
# You fit the second model twice. The coefficients are the same both times; what changes is how certain they look. The question of the lab is how much of your confidence depends on treating respondents from the same country as unrelated to each other.
#
# **Estimated time:** 50 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** You need the file you saved in Lab M1L4 (`ess_clean.parquet`). It already contains all countries, so there is nothing else to download. If you start the course with this module, run the catch-up notebook first (page "Setup: ESS data" of the course website); it creates the file in about ten minutes.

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

# %% [markdown] setup
# ### Prepare the variables
#
# Nothing to fill in. The cell adds a few columns that make the results easier to read:
#
# | Column | Made from | What it holds |
# |---|---|---|
# | `age10` | `agea` | age in tens of years, so that a coefficient describes ten years instead of one (Video 2.1.1) |
# | `gender` | `gndr` | `man` or `woman` instead of 1 and 2 |
# | `place` | `domicil` | where the respondent lives, in words, from `big city` to `farm` |
# | `psu_id` | `cntry` and `psu` | the sampling unit, with the country in front, so that a number used in two countries does not join two different places |
#
# `map({1: 'man', 2: 'woman'})` replaces each code by a word. `pd.Categorical(..., categories=[...])` stores the order of the words; the first one will be the **reference category** in a model.
#
# Two more variables, `edu3` (education: lower, medium, higher) and `vote_bin` (1 voted, 0 did not vote), come from Lab M1L4. If your file is the one from Lab M1L2, the cell creates them by the same rules.

# %% setup
if 'edu3' not in clean:
    levels = {1: 'lower', 2: 'lower', 3: 'medium', 4: 'medium', 5: 'higher', 6: 'higher', 7: 'higher'}
    clean['edu3'] = pd.Categorical(clean['eisced'].map(levels), categories=['lower', 'medium', 'higher'], ordered=True)
if 'vote_bin' not in clean:
    clean['vote_bin'] = clean['vote'].map({1: 1, 2: 0, 3: np.nan})     # 3 = not eligible to vote

places = {1: 'big city', 2: 'suburbs', 3: 'town', 4: 'village', 5: 'farm'}
clean['age10'] = clean['agea'] / 10
clean['gender'] = clean['gndr'].map({1: 'man', 2: 'woman'})
clean['place'] = pd.Categorical(clean['domicil'].map(places), categories=list(places.values()))
clean['psu_id'] = clean['cntry'] + '_' + clean['psu'].astype(str)
print('Countries:', clean['cntry'].nunique())

# %% [markdown] task-1
# ## Task 1. Who reports having voted?
#
# ### 1a. Select the respondents
#
# Nothing to fill in. What the cell does:
#
# 1. It keeps one country.
# 2. `dropna(subset=[...])` removes respondents with a missing value in any variable of the model. People who were not eligible to vote are missing in `vote_bin`, so they are removed too: the question is who used the right to vote among those who had it.
# 3. `w` is the analysis weight divided by its own mean. The weights then have a mean of 1. This does not change any result, but the sum of the weights now equals the number of respondents.
# 4. The last line prints the weighted percentage of reported voters in each education group, before any model.

# %% task-1
COUNTRY = 'PL'

v = clean[clean['cntry'] == COUNTRY].dropna(
    subset=['vote_bin', 'age10', 'gender', 'edu3', 'place', 'psu']).copy()
v['w'] = v['anweight'] / v['anweight'].mean()
print('Respondents in the country:', (clean['cntry'] == COUNTRY).sum(), ' in the model:', len(v))
print(f"Reported turnout: {100 * np.average(v['vote_bin'], weights=v['w']):.1f}%")
for level, g in v.groupby('edu3', observed=True):
    print(f"  {level} education: {100 * np.average(g['vote_bin'], weights=g['w']):.1f}%")

# %% [markdown] task-1
# These groups differ in other ways too. For example, older people more often have lower education, and older people more often report voting. A model compares people of the same age, gender and place of residence.
#
# ### 1b. Two decisions about the model
#
# Fill in two gaps.
#
# **`FAMILY`: what kind of outcome is it?** Write one of these words:
#
# | Word | For an outcome that is | Example |
# |---|---|---|
# | `gaussian` | a number on a scale | satisfaction from 0 to 10; gives a linear model |
# | `binomial` | one of two possibilities | owns a car or does not; gives a logistic model |
#
# **`CLUSTER`: which respondents may resemble each other?** People from the same **cluster** are not independent, and the standard errors must allow for that. Write one of these names:
#
# | Column | The clusters are |
# |---|---|
# | `cntry` | countries |
# | `psu_id` | sampling units: areas, such as municipalities, in which respondents were selected |
#
# Remember that Model 1 uses data from one country only.
#
# <details><summary><b>Hint for FAMILY</b></summary>
#
# The outcome `vote_bin` is 1 for people who voted and 0 for people who did not. How many possibilities is that?
#
# </details>
#
# <details><summary><b>Hint for CLUSTER</b></summary>
#
# The method compares many clusters with each other. How many different countries are there in the table `v`?
#
# </details>

# %% task-1
FAMILY = 'binomial'  #? FAMILY = '___'  # FILL IN: gaussian or binomial
CLUSTER = 'psu_id'  #? CLUSTER = '___'  # FILL IN: cntry or psu_id

# %% task-1 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
print(f'Python now remembers: FAMILY = {FAMILY!r}, CLUSTER = {CLUSTER!r}')
assert FAMILY in ('gaussian', 'binomial'), f'FAMILY must be gaussian or binomial, spelled as in the table. {fix}'
assert FAMILY == 'binomial', (
    'FAMILY: "gaussian" gives a linear model, which can predict a turnout above 100%. '
    f'The outcome here has only two values, voted and did not vote. {fix}')
assert CLUSTER in ('cntry', 'psu_id'), f'CLUSTER must be cntry or psu_id, spelled as in the table. {fix}'
assert CLUSTER == 'psu_id', (
    f'CLUSTER: the table holds one country, so "cntry" gives a single cluster, and there is nothing to compare it with. {fix}')
print(f'Task 1b: correct. Sampling units in the model: {v[CLUSTER].nunique()}')

# %% [markdown] task-1
# ### 1c. Fit the model
#
# Nothing to fill in. How to read the code:
#
# - **The formula** `'vote_bin ~ age10 + C(gender) + ...'` describes the model. On the left of `~` is the outcome, on the right the predictors. `C(...)` marks a variable made of categories.
# - `smf.glm(...)` prepares the model and `.fit(...)` calculates it.
# - `freq_weights` passes the weight, and `cov_type='cluster'` with `groups` asks for standard errors that allow for clusters.
# - `filterwarnings` hides one message of the library, "cov_type not fully supported with freq_weights". It is a general caution. We calculated the standard errors of this model by hand, and they agree with the library.
#
# The result is a table of **odds ratios**. A row such as `C(edu3)[T.higher]` compares the category in the brackets, higher education, with the reference category, which has no row: lower education. The other reference categories are `man` and `big city`.

# %% task-1
import warnings
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore', message='cov_type not fully supported')
families = {'gaussian': sm.families.Gaussian(), 'binomial': sm.families.Binomial()}

m1 = smf.glm('vote_bin ~ age10 + C(gender) + C(edu3) + C(place)', data=v,
             family=families[FAMILY], freq_weights=v['w']
             ).fit(cov_type='cluster', cov_kwds={'groups': v[CLUSTER]})

odds_ratios = np.exp(m1.params)                 # the model works with logarithms; exp() undoes them
limits = np.exp(m1.conf_int())
pd.DataFrame({'odds ratio': odds_ratios, 'CI low': limits[0], 'CI high': limits[1]}).drop('Intercept').round(2)

# %% [markdown] task-1
# **How to read it.** An odds ratio above 1 means that voting is reported more often, below 1 less often. If the interval from `CI low` to `CI high` contains 1, the data do not show in which direction the groups differ. Rows with few respondents, such as `farm`, have very wide intervals.
#
# **A common error.** An odds ratio of 5 does not mean "five times as likely to vote". Odds are the probability of voting divided by the probability of not voting. What an odds ratio means in percentage points depends on where a person starts.

# %% [markdown] task-2
# ## Task 2. A result people can understand
#
# ### 2a. Average marginal effects
#
# Nothing to fill in. The **average marginal effect** (AME) answers a simple question: by how many percentage points does the predicted probability of voting differ between two education groups, other things in the model being equal?
#
# The function `ame` is explained in Reading R2.1. You do not need to follow every line. What it does:
#
# 1. It pretends that **everyone** in the table has lower education, and predicts each person's probability of voting. Age, gender and place stay as they are.
# 2. It does the same with medium (or higher) education.
# 3. It subtracts the first prediction from the second for each person, and averages the differences with the weight.
# 4. It repeats this for 4,000 slightly different sets of coefficients that the data would also allow. The middle 95% of the results is the confidence interval.

# %% task-2
def ame(model, var, level, w, draws=4000, seed=1):
    """Weighted average marginal effect of one category of `var` against its reference category."""
    names = model.model.exog_names
    cols = [i for i, n in enumerate(names) if n.startswith(f'C({var}')]      # indicators of var
    col = [i for i in cols if names[i].endswith(f'[T.{level}]')][0]          # indicator of level
    X1, X0 = model.model.exog.copy(), model.model.exog.copy()
    X1[:, cols], X0[:, cols] = 0, 0                                          # everyone in the reference
    X1[:, col] = 1                                                           # everyone in level
    prob = lambda b: 1 / (1 + np.exp(-b))
    est = lambda b: np.average(prob(X1 @ b) - prob(X0 @ b), weights=w)
    sims = np.random.default_rng(seed).multivariate_normal(model.params, model.cov_params(), draws)
    return est(model.params.to_numpy()), np.percentile([est(b) for b in sims], [2.5, 97.5])

effects = {}
for level in ('medium', 'higher'):
    value, (low, high) = ame(m1, 'edu3', level, w=v['w'])
    effects[level] = value
    print(f'AME, {level} versus lower education: {100 * value:.1f} percentage points '
          f'(95% CI {100 * low:.1f} to {100 * high:.1f})')

# %% [markdown] task-2
# For Poland, compare the second line with Video 2.1.2: it reports 0.183, which is the same as 18.3 percentage points.
#
# ### 2b. Which number do you report?
#
# A colleague fitted the same model for another country. You want to say in which country education matters more for voting. Which number do you both report? Write one of these names in the gap:
#
# | Name | What it is |
# |---|---|
# | `odds_ratio` | how many times larger the odds of voting are |
# | `AME` | the average difference in the probability of voting, in percentage points |
#
# <details><summary><b>Hint</b></summary>
#
# The size of one of them also depends on how much the model leaves unexplained, which differs between countries. See the last table in section 3 of Reading R2.1.
#
# </details>

# %% task-2
MEASURE = 'AME'  #? MEASURE = '___'  # FILL IN: odds_ratio or AME

# %% task-2 check
assert MEASURE in ('odds_ratio', 'AME'), (
    f'"{MEASURE}" is not in the table. Write odds_ratio or AME. Correct it in the cell above, RUN THAT CELL, and only then run this one.')
assert MEASURE == 'AME', (
    'The scale of an odds ratio depends on the unexplained variation in each model, so two countries can have different '
    'odds ratios even if education matters equally. Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print('Task 2b: correct. The AME is not perfect, but it is much easier to compare.')

# %% [markdown] task-2
# ### 2c. One sentence
#
# Write one sentence about higher education for a reader who does not know what a model is. Say **how many percentage points**, **compared with whom**, and **which other characteristics are equal**.

# %% [markdown] task-2 student
# *Your sentence:*

# %% [markdown] task-2 solution
# **Example.** In Poland, respondents with higher education are on average about 18 percentage points more likely to report having voted than respondents with lower education of the same age, gender and type of place of residence (95% confidence interval 13 to 24).

# %% [markdown] task-2
# Python cannot judge your sentence. Check it yourself:
#
# - [ ] Does it say "percentage points", and not "percent" or "times"?
# - [ ] Does it name the group you compare with?
# - [ ] Does it say "report having voted"? In surveys, more people say they voted than official results show.
# - [ ] Does it avoid saying that education **causes** voting?

# %% [markdown] task-3
# ## Task 3. Satisfaction with democracy in all countries
#
# ### 3a. Prepare the data
#
# Nothing to fill in. The outcome `stfdem` is satisfaction with the way democracy works in the country, from 0 (extremely dissatisfied) to 10 (extremely satisfied). There are two new predictors: `ppltrst`, trust in other people from 0 to 10, and `polintr`, interest in politics.
#
# The cell also counts the countries. The method used below needs many of them, so the notebook stops if there are fewer than 20.

# %% task-3
variables = ['stfdem', 'age10', 'gender', 'edu3', 'ppltrst', 'polintr']
a = clean.dropna(subset=variables).copy()
a['w'] = a['anweight'] / a['anweight'].mean()
n_countries = a['cntry'].nunique()
print(f'Respondents in the file: {len(clean)}, in the model: {len(a)} ({100 * len(a) / len(clean):.1f}%)')
print('Countries:', n_countries)

if n_countries < 20:
    message = f'Only {n_countries} countries: too few for standard errors clustered by country.'
    if DATA_SOURCE != 'synthetic':
        raise ValueError(message + ' Use the ESS file with all countries (see the page "Setup: ESS data").')
    print(message, 'On synthetic data we continue, only to show the code.')

share = (a.groupby('cntry')['w'].sum() / a['w'].sum()).sort_values(ascending=False)
print(f"The five countries with the largest share of the weights: {', '.join(share.index[:5])} "
      f'({100 * share.iloc[:5].sum():.0f}% together)')

# %% [markdown] task-3
# The last line matters for the interpretation. `anweight` gives each country an influence in proportion to its population, so the results describe mostly the largest countries.
#
# ### 3b. In which direction does `polintr` run?
#
# Before you interpret a coefficient, check what a higher number means. These are the answers to the question "How interested would you say you are in politics?":
#
# | Code | Answer |
# |---|---|
# | 1 | very interested |
# | 2 | quite interested |
# | 3 | hardly interested |
# | 4 | not at all interested |
#
# Complete the sentence: "A higher value of `polintr` means ... interest in politics." Write `more` or `less` in the gap.
#
# <details><summary><b>Hint</b></summary>
#
# Compare the answer with code 1 and the answer with code 4. Who is interested?
#
# </details>

# %% task-3
HIGHER_MEANS = 'less'  #? HIGHER_MEANS = '___'  # FILL IN: more or less

# %% task-3 check
assert HIGHER_MEANS in ('more', 'less'), (
    f'You wrote "{HIGHER_MEANS}". Write more or less. Correct it in the cell above, RUN THAT CELL, and only then run this one.')
assert HIGHER_MEANS == 'less', (
    'Look at the table again: 4, the highest code, is "not at all interested". '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print('Task 3b: correct. A negative coefficient of polintr will mean: less interested, less satisfied.')

# %% [markdown] task-3
# ### 3c. Choose the clusters for the second model
#
# You will fit the same linear model twice:
#
# - `m2_robust` treats all respondents as independent of each other. Its standard errors (type `HC1`) allow only for unequal spread and weights.
# - `m2_cluster` allows respondents from the same cluster to resemble each other.
#
# This time the data come from many countries. People in one country share a government, an economy and a translation of the questionnaire, and the link between, for example, age and satisfaction can differ from country to country. Which clusters take this into account? Write one of these names in the gap:
#
# | Column | The clusters are |
# |---|---|
# | `cntry` | countries |
# | `psu_id` | sampling units inside the countries |
#
# <details><summary><b>Hint</b></summary>
#
# See the table in section 2 of Reading R2.1, the row "Many countries, question about individual-level relationships".
#
# </details>

# %% task-3
CLUSTER_2 = 'cntry'  #? CLUSTER_2 = '___'  # FILL IN: cntry or psu_id

# %% task-3 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
assert CLUSTER_2 in ('cntry', 'psu_id'), f'CLUSTER_2 must be cntry or psu_id, spelled as in the table. {fix}'
assert CLUSTER_2 == 'cntry', (
    'Sampling units were the right choice for one country. Here they would miss what people in a whole country share, '
    f'because two sampling units in the same country would count as unrelated. {fix}')
print(f'Task 3c: correct. Number of clusters: {a[CLUSTER_2].nunique()}')

# %% [markdown] task-3
# ### 3d. Fit the model twice
#
# Nothing to fill in. `smf.wls` is a linear model with weights. The part `C(cntry)` adds an indicator for each country, so that people are compared with others **in the same country**. The two models differ only in `cov_type`, the way the standard errors are calculated.

# %% task-3
formula = 'stfdem ~ age10 + C(gender) + C(edu3) + ppltrst + polintr + C(cntry)'
model = smf.wls(formula, data=a, weights=a['w'])

m2_robust = model.fit(cov_type='HC1')
m2_cluster = model.fit(cov_type='cluster', cov_kwds={'groups': a[CLUSTER_2]})
print('Both models are fitted. Respondents:', int(m2_cluster.nobs))

# %% [markdown] task-4
# ## Task 4. The same coefficients, different certainty
#
# ### 4a. Both models in one table
#
# Nothing to fill in. `summary_col` puts models side by side. `keep` lists the rows to show; the country indicators are left out of the table, but they are in the model. The numbers in brackets are standard errors.

# %% task-4
from statsmodels.iolib.summary2 import summary_col

keep = ['age10', 'C(gender)[T.woman]', 'C(edu3)[T.medium]', 'C(edu3)[T.higher]', 'ppltrst', 'polintr']
table = summary_col([m2_robust, m2_cluster], stars=False, float_format='%.3f',
                    model_names=['Robust SE', 'Clustered by country'],
                    regressor_order=keep, drop_omitted=True,
                    info_dict={'N': lambda m: f'{int(m.nobs)}'})
print(table)

# %% [markdown] task-4
# ### 4b. Compare the confidence intervals
#
# Nothing to fill in. The first table shows the 95% confidence intervals of both models. The column `SE ratio` says how many times larger the clustered standard error is. The plot shows the same intervals; the dashed line marks zero, no difference.

# %% task-4
import matplotlib.pyplot as plt

names = ['age, ten years', 'woman (ref. man)', 'medium education (ref. lower)',
         'higher education (ref. lower)', 'trust in people', 'less interest in politics']
r, c = m2_robust.conf_int().loc[keep], m2_cluster.conf_int().loc[keep]
intervals = pd.DataFrame({'coefficient': m2_cluster.params[keep],
                          'robust low': r[0], 'robust high': r[1],
                          'clustered low': c[0], 'clustered high': c[1],
                          'SE ratio': m2_cluster.bse[keep] / m2_robust.bse[keep],
                          'p robust': m2_robust.pvalues[keep], 'p clustered': m2_cluster.pvalues[keep]})
intervals.index = names

fig, ax = plt.subplots(figsize=(8, 4.5))
y = np.arange(len(names))[::-1]
for which, shift, color, marker in (('robust', 0.15, '#0072B2', 'o'), ('clustered', -0.15, '#D55E00', 's')):
    half = (intervals[f'{which} high'] - intervals[f'{which} low']) / 2
    ax.errorbar(intervals['coefficient'], y + shift, xerr=half, fmt=marker, color=color, capsize=3, label=which)
ax.axvline(0, color='grey', linestyle='--', linewidth=1)
ax.set_yticks(y, names)
ax.set_xlabel('Difference in satisfaction with democracy (points on a 0–10 scale), 95% CI')
ax.set_title('Same coefficients, different intervals')
ax.legend(title='Standard errors')
fig.tight_layout()
plt.show()
intervals.round(3)

# %% [markdown] task-4
# **How to read it.**
#
# - Each pair of markers is in the same place: clustering does not change the coefficients.
# - An `SE ratio` of 2 means that the interval is twice as wide.
# - A p-value shown as `0.000` is not zero: it is smaller than 0.0005.
#
# Find a predictor whose interval excludes zero in one model and contains zero in the other. You will need it in Task 6.
#
# <details><summary><b>Why is the ratio not always above 1?</b></summary>
#
# Clustering by country makes an interval wider mainly when the relationship differs between countries. It is an estimate too, based on about 30 countries, so for a single predictor it can come out slightly smaller. That is not a reason to choose the smaller one: you choose the type of standard error before you see the results.
#
# </details>

# %% [markdown] task-5
# ## Task 5. Does the model deserve to be interpreted?
#
# Nothing to fill in: you run four checks from Video 2.1.3 and read the results. The model in the video did not include interest in politics, so its numbers differ a little from yours.
#
# ### 5a. Residuals
#
# A **residual** is the real answer minus the answer predicted by the model. Each dot is one respondent. The orange line joins the average residuals in 20 groups of equal size, from the lowest to the highest prediction.

# %% task-5
fitted, resid = m2_cluster.fittedvalues, m2_cluster.resid
groups = pd.qcut(fitted, 20, labels=False, duplicates='drop')

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(fitted, resid, s=2, alpha=0.15, color='#0072B2')
ax.plot(fitted.groupby(groups).mean(), resid.groupby(groups).mean(), color='#D55E00', linewidth=2, label='average residual')
ax.axhline(0, color='grey', linestyle='--', linewidth=1)
ax.set_xlabel('Predicted satisfaction')
ax.set_ylabel('Residual')
ax.set_title('Residuals against predictions')
ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown] task-5
# **How to read it.** The slanted bands are not a fault: the answer can only be one of eleven whole numbers, and each band is one of them. Look at the orange line. If it stays close to zero, the model has no strong curve that it misses.
#
# ### 5b. Predictors that overlap
#
# The **variance inflation factor** (VIF) shows how far a predictor can be predicted from the others. 1 means not at all. Above 5 look closer, above 10 make a decision.

# %% task-5
from statsmodels.stats.outliers_influence import variance_inflation_factor

X, columns = model.exog, model.exog_names
vif = pd.Series([variance_inflation_factor(X, columns.index(k)) for k in keep], index=names, name='VIF')
vif.round(2)

# %% [markdown] task-5
# ### 5c. The largest weights
#
# A few respondents with very large weights could decide the result. The cell limits the largest 1% of the weights to the value at the 99th percentile, fits the model again, and expresses the change of each coefficient in standard errors. This is a check, not a better model.

# %% task-5
top = a['w'] >= a['w'].quantile(0.99)
print(f"The largest 1% of the weights carry {100 * a.loc[top, 'w'].sum() / a['w'].sum():.0f}% of the total weight.")

a['w_trim'] = a['w'].clip(upper=a['w'].quantile(0.99))
trimmed = smf.wls(formula, data=a, weights=a['w_trim']).fit()
trim = pd.DataFrame({'all weights': m2_cluster.params[keep], 'limited weights': trimmed.params[keep]})
trim['change in SE'] = (trim['limited weights'] - trim['all weights']) / m2_cluster.bse[keep]
trim.index = names
trim.round(3)

# %% [markdown] task-5
# A change well below one standard error means that the conclusion does not rest on a few people.
#
# ### 5d. Is the line for age straight?
#
# The **RESET** test asks whether curved terms would improve the model. With tens of thousands of respondents it reacts to very small departures, so a small p-value is a reason to look, not a verdict. Following Reading R2.1, it is run without weights and without the country indicators.
#
# Age is the usual suspect. The cell adds the square of age, `I(age10 ** 2)`, and plots how satisfaction differs from that of a person aged 50, other things being equal.

# %% task-5
from statsmodels.stats.diagnostic import linear_reset

reset = linear_reset(smf.ols('stfdem ~ age10 + C(gender) + C(edu3) + ppltrst + polintr', data=a).fit(), power=2, use_f=True)
print(f'RESET: F = {float(reset.fvalue):.1f}, p = {float(reset.pvalue):.3f}')

m2_curve = smf.wls(formula + ' + I(age10 ** 2)', data=a, weights=a['w']).fit(
    cov_type='cluster', cov_kwds={'groups': a[CLUSTER_2]})
b1, b2 = m2_curve.params['age10'], m2_curve.params['I(age10 ** 2)']
p2 = m2_curve.pvalues['I(age10 ** 2)']
print(f"Squared age: {b2:.3f}, p {'< 0.001' if p2 < 0.001 else f'= {p2:.3f}'}")

age = np.arange(18, 86) / 10
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(10 * age, m2_cluster.params['age10'] * (age - 5), color='#0072B2', linestyle='--', label='straight line')
ax.plot(10 * age, b1 * (age - 5) + b2 * (age ** 2 - 25), color='#D55E00', label='with squared age')
ax.axhline(0, color='grey', linewidth=0.8)
ax.set_xlabel('Age')
ax.set_ylabel('Difference from age 50 (points)')
ax.set_title('Satisfaction with democracy by age')
ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown] task-5
# **How to read it.** If the two lines are far apart, one number for age hides something: for example, that the youngest and the oldest are both more satisfied than people in the middle. In a report you would then show the curve, or at least say that the relationship is not a straight line.
#
# ### 5e. Note the checks
#
# Write one or two sentences for your methods note: which checks you ran, and what you found. Mention them also when nothing was found.

# %% [markdown] task-5 student
# *Your note:*

# %% [markdown] task-5 solution
# **Example.** Residual plots show no strong curvature, the variance inflation factors are at most 2.1, and limiting the largest 1% of the weights changes no coefficient by more than 0.4 standard errors. The RESET test rejects the linear form (F = 9.7, p = 0.002); the relationship with age is curved, with the lowest satisfaction at about 54 years, so the single coefficient for age should not be read as a steady decline.

# %% [markdown] task-6
# ## Task 6. Save the results and write a conclusion
#
# ### 6a. Save
#
# Nothing to fill in. The cell saves two small files in the folder `outputs`. They hold results only, no answers of respondents. You will use `m2l1_table.txt` in Lesson 3.1. Its heading lists what a reader needs: the outcome, the weight, the type of standard error, the number of cases, and the reference categories.

# %% task-6
heading = f'''Linear model (weighted least squares). Outcome: satisfaction with democracy, 0-10.
Weight: anweight, rescaled to mean 1. Country indicators included (not shown).
Standard errors clustered by country; clusters: {n_countries}. N = {int(m2_cluster.nobs)}.
Reference categories: man; lower education. polintr: 1 very interested, 4 not at all interested.
'''
report = pd.DataFrame({'coefficient': m2_cluster.params[keep], 'SE': m2_cluster.bse[keep],
                       'CI low': c[0], 'CI high': c[1], 'p': m2_cluster.pvalues[keep]})
report.index = names
(OUT / 'm2l1_table.txt').write_text(heading + '\n' + report.round(3).to_string() + '\n', encoding='utf-8')
intervals.to_csv(OUT / 'm2l1_intervals.csv')
print((OUT / 'm2l1_table.txt').read_text(encoding='utf-8'))

# %% [markdown] task-6
# ### 6b. The conclusion
#
# Imagine that you had ignored the countries and used only the column "Robust SE". Write four or five sentences:
#
# 1. What did not change between the two models?
# 2. Which result would you have reported with too much confidence? Give its coefficient and both intervals.
# 3. Which results hold in both models? For `polintr`, remember what a higher value means.
# 4. Whom do these results describe, and what do they not show?

# %% [markdown] task-6 student
# *Your conclusion:*

# %% [markdown] task-6 solution
# **Example.** The coefficients are identical in both models; only the standard errors differ. With robust standard errors I would have reported that people with medium education are less satisfied with democracy than people with lower education (−0.23 points, 95% CI −0.35 to −0.12). When the standard errors allow for differences between countries, the interval reaches from −0.47 to 0.00, so the data do not settle whether there is a difference. Two results hold in both models: satisfaction is higher among people who trust others more (0.23 points for each step of the trust scale) and lower among those less interested in politics (−0.24 points for each step). The results describe mostly the largest countries, and they show associations, not causes.

# %% [markdown] task-6
# Python cannot judge your conclusion. Check it yourself:
#
# - [ ] Do you say that the coefficients did not change?
# - [ ] Do you name at least one result whose interval became much wider, with numbers?
# - [ ] Do you avoid writing "there is no difference"? An interval that contains zero means that the data do not settle the question.
# - [ ] Is the direction of `polintr` right?
# - [ ] Do the numbers agree with the table?

# %% [markdown] optional
# ## Optional: a model with two levels
#
# This part is not assessed. Nothing to fill in.
#
# So far the countries were something to take into account. A **multilevel model** estimates how much countries differ. `smf.mixedlm` with `groups` gives every country its own starting level. The **intraclass correlation** (ICC) is the share of the remaining variation that lies between countries and not between people in the same country.

# %% optional
mixed = smf.mixedlm('stfdem ~ age10 + C(gender) + C(edu3)', data=a, groups=a['cntry']).fit()
between, within = float(mixed.cov_re.iloc[0, 0]), mixed.scale
print(f'Variance between countries: {between:.2f}')
print(f'Variance within countries:  {within:.2f}')
print(f'Intraclass correlation:     {between / (between + within):.2f}')

# %% [markdown] optional
# **Limits of this illustration.** `MixedLM` does not accept sampling weights, so every respondent counts the same. The variance between countries is estimated from about 30 countries only, so it is imprecise, however many respondents there are. On synthetic data this cell prints several warnings, because the synthetic countries hardly differ; you can ignore them there.

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).

# %% completion
assert set(effects) == {'medium', 'higher'}, 'The average marginal effects are missing. Run the cells of Task 2 again.'
assert np.allclose(m2_robust.params, m2_cluster.params), 'The two models differ. Run the cells of Task 3 again, from 3a.'
assert (OUT / 'm2l1_table.txt').exists(), 'The table is not saved. Run the cell in Task 6a.'
print('Lab M2L1 is complete.')

# %% [markdown] completion
# **What to take from this lab.** For a yes-or-no outcome, report average marginal effects in percentage points. For a model that joins many countries, add country indicators and cluster the standard errors by country. Decide on the clusters before you look at the results.
#
# **To repeat Model 1 for another country**, change `COUNTRY` in Task 1a and run the cells of Tasks 1 and 2 again. Country codes are listed in the ESS documentation, for example `DE` for Germany.
#
# **Limits**
#
# - **Reported voting.** More people say they voted than official results show. Model 1 describes what people report.
# - **Large countries dominate.** The pooled coefficients describe mostly the most populous countries.
# - **About 30 countries.** This is the lower end of what clustering by country needs. The standard errors may still be a little too small, so treat a result that is only just significant with caution.
# - **The same meaning everywhere?** The model assumes that satisfaction with democracy means the same in every country. Lesson 2.2 shows how to test such an assumption for sets of questions.
