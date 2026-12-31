"""Lab M1L3: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M1L3 — Country Data Profile, First Draft
#
# **Research problem.** Your colleagues will analyse political trust in one ESS country. Before they start, they need a short data profile: who is in the sample, what is missing and why, and how far weighting changes the results. You choose the country and write the first draft. The module assignment builds on it.
#
# **Estimated time:** 50 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** This lab uses the file `ess_clean_step1.parquet`, which you saved at the end of Lab M1L2.

# %% include how-to-work

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself. The country is Germany, as in Video 1.3.3; with another country your numbers and conclusions will differ.*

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
# ## Task 1. Who is in the sample?
#
# ### 1a. Choose a country
#
# Run the first cell to see which countries are in your file. Each country has a code of two capital letters, for example `FR` for France or `PL` for Poland.
#
# Then write the code of your country in the second cell, between the quotation marks. You can choose any country from the list. If you want to compare your results with the answer key, choose Germany, `DE`.

# %% task-1
print(', '.join(sorted(clean['cntry'].unique())))

# %% task-1
COUNTRY = 'DE'  #? COUNTRY = '___'  # FILL IN: a country code from the list above

# %% task-1 check
assert COUNTRY in set(clean['cntry']), (
    f'"{COUNTRY}" is not in the file. Write one of the codes listed above, two capital letters between quotation marks. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print('Task 1a: your country is', COUNTRY)

# %% [markdown] task-1
# If you change the country later, run all the cells below again. Otherwise some results on the screen will still describe the old country.
#
# ### 1b. Describe the respondents
#
# Nothing to fill in here. What the cell does:
#
# 1. `clean['cntry'] == COUNTRY` asks of every row whether it belongs to your country. The square brackets keep the rows for which the answer is yes. `.copy()` makes a separate table, called `c`, so that nothing you do here changes `clean`.
# 2. `gndr` is coded 1 for men and 2 for women. `map` replaces the codes with words.
# 3. `pd.cut` divides age into four groups. `bins` lists the boundaries: each group starts just above one boundary and ends at the next, so `[14, 29, ...]` gives the group 15 to 29.
# 4. The function `describe_sample` counts the respondents in each group and calculates percentages. `fillna('missing')` keeps people with no recorded age or gender visible.

# %% task-1
c = clean[clean['cntry'] == COUNTRY].copy()

c['gender'] = c['gndr'].map({1: 'male', 2: 'female'})
c['agegroup'] = pd.cut(c['agea'], bins=[14, 29, 49, 69, 120],
                       labels=['15-29', '30-49', '50-69', '70+'])

def describe_sample(var):
    """Number and percentage of respondents in each group, without weights."""
    counts = c[var].astype(object).fillna('missing').value_counts().sort_index()
    return pd.DataFrame({'respondents': counts, 'percent': (counts / len(c) * 100).round(1)})

print('Respondents in', COUNTRY + ':', len(c))
print(describe_sample('gender'))
print(describe_sample('agegroup'))

# %% [markdown] task-1
# These percentages are **unweighted**: every respondent counts once. They describe the people who were interviewed, not the population of the country. You will need the size of the age groups in Task 4.

# %% [markdown] task-2
# ## Task 2. What is missing, and why?
#
# The profile covers six variables:
#
# | Variable | Question |
# |---|---|
# | `trstprl` | trust in the national parliament (0 to 10) |
# | `trstlgl` | trust in the legal system (0 to 10) |
# | `trstplt` | trust in politicians (0 to 10) |
# | `stfdem` | satisfaction with the way democracy works (0 to 10) |
# | `vote` | voted in the last national election |
# | `hinctnta` | household income, in ten groups (deciles) |
#
# For each variable you want the percentage of respondents who refused, did not know, or gave no answer. The reasons are in the columns that end in `_miss`.
#
# What the cell does:
#
# 1. The part in curly brackets goes through the six variables. For each it counts the reasons with `value_counts()` and divides by a number of respondents.
# 2. `pd.DataFrame(...)` puts the results in one table, and `.T` turns the table, so that variables are in rows and reasons in columns.
# 3. `fillna(0)` writes 0 where a reason does not occur.
#
# Fill in the gap: by which number should the counts be divided, so that the result is a percentage of **all respondents** in the country? Choose one:
#
# - `len(c)`: the number of rows in the table `c`
# - `c[v].count()`: the number of respondents with a valid answer to the question
# - `c[v].isna().sum()`: the number of respondents without a valid answer
#
# <details><summary><b>Hint</b></summary>
#
# The table has one row per respondent. A question that somebody refused to answer still has a row. Example: of 200 respondents, 180 answered and 20 refused. The share of refusals among all respondents is 20 / 200 = 10%.
#
# </details>

# %% task-2
VARS = ['trstprl', 'trstlgl', 'trstplt', 'stfdem', 'vote', 'hinctnta']

miss_table = pd.DataFrame({
    v: c[v + '_miss'].value_counts() / len(c) * 100  #? v: c[v + '_miss'].value_counts() / ___ * 100  # FILL IN: len(c), c[v].count() or c[v].isna().sum()
    for v in VARS
}).T.fillna(0)
miss_table['total'] = miss_table.sum(axis=1)
miss_table.round(1)

# %% task-2 check
for v in VARS:
    true_share = c[v].isna().mean() * 100          # empty cells as a percentage of all rows
    assert abs(miss_table.loc[v, 'total'] - true_share) < 0.001, (
        f'{v}: the table says {miss_table.loc[v, "total"]:.1f}% missing, but {true_share:.1f}% of all respondents have no '
        'valid answer. Divide by the number of all respondents. Correct it in the cell above, RUN THAT CELL, '
        'and only then run this one.')
print('Task 2: the table shows percentages of all respondents.')

# %% [markdown] task-2
# Read the table row by row. Which variable has the most missing answers? Is the main reason a refusal or "don't know"? The two are different: a person who refuses has an answer and does not want to give it, while a person who says "don't know" may have none.
#
# A value of 0.0 means that the reason is very rare or does not occur at all.
#
# None of the six questions has a "not applicable" code. On `vote`, people who were not eligible to vote have the value 3. This is a valid answer, so they are not in this table.

# %% [markdown] task-3
# ## Task 3. Do the gaps occur together?
#
# Some people skip one question; others skip a whole group of questions. The library `missingno` shows this in two charts. Nothing to fill in.
#
# **The matrix** draws every respondent as a thin horizontal line and every variable as a column. Dark means that there is an answer, white means that it is missing. If the same people skip several questions, white lines run across several columns.

# %% task-3
import matplotlib.pyplot as plt
import missingno as msno

msno.matrix(c[VARS], sparkline=False, figsize=(9, 5), fontsize=11)
plt.title(f'Missing answers in {COUNTRY} (white = missing)')
plt.show()

# %% [markdown] task-3
# The matrix shows at a glance where most gaps are. With more than a thousand respondents the lines are very thin, so some gaps are not visible at all. And when only one or two per cent of the answers are missing, it is hard to see whether they belong to the same people. For that you need numbers.
#
# The next table gives, for each pair of variables, the correlation between being missing on one and being missing on the other:
#
# - close to **0**: a gap on one variable says almost nothing about a gap on the other
# - close to **1**: the same people skip both questions
# - below 0: people who skip one question tend to answer the other
#
# `isna()` turns every cell into "missing" or "not missing", and `corr()` calculates the correlations. The same numbers are then drawn as a **heatmap**. A variable with no missing answers has `NaN` in the table and is left out of the heatmap. The heatmap shows each pair once and leaves numbers very close to 0 blank.

# %% task-3
together = c[VARS].isna().corr().round(2)
print(together)

msno.heatmap(c[VARS], figsize=(8, 5), fontsize=11)
plt.title(f'Do gaps occur together? {COUNTRY}')
plt.show()

# %% [markdown] task-3 student
# State in one or two sentences whether the gaps occur together, and for which variables. Name the highest correlation outside the diagonal (the diagonal compares each variable with itself).
#
# *Your answer:*

# %% [markdown] task-3 solution
# **Answer.** The gaps on the three trust questions and on satisfaction with democracy partly occur together. The highest correlation is between trust in the legal system and trust in politicians (0.42). Gaps on income are almost unrelated to the others (0.07 or less), so they probably have a different cause.

# %% [markdown] task-4
# ## Task 4. Is missing income related to age?
#
# If answers were missing completely at random (MCAR), every age group would have about the same share of missing answers. Check this for income, `hinctnta`, which usually has the most missing answers of the six.
#
# First create a new variable, `income_missing`, with one of two values for each respondent: one number if income is missing, another if it was given. The usual choice is 1 and 0. The mean of such a variable is then the **share of missing answers**: with values 1, 0, 0, 0 the mean is 1 / 4 = 0.25, that is 25%.
#
# `np.where(condition, A, B)` gives `A` where the condition is true and `B` where it is not. The condition here is `c['hinctnta'].isna()`, "income is missing". Fill in the two gaps: the first is the number for people whose income **is missing**, the second for people who **gave** their income.
#
# <details><summary><b>Hint</b></summary>
#
# The mean should tell you the share of people with a *missing* income, so these people get the 1. If you swap the numbers, the mean is the share of people who answered.
#
# </details>

# %% task-4
import numpy as np

c['income_missing'] = np.where(c['hinctnta'].isna(), 1, 0)  #? c['income_missing'] = np.where(c['hinctnta'].isna(), ___, ___)  # FILL IN: first the number for missing, then the number for answered

# %% task-4 check
assert set(c['income_missing']) <= {0, 1}, (
    'income_missing should contain only the numbers 1 and 0. Correct it in the cell above, RUN THAT CELL, '
    'and only then run this one.')
assert c['income_missing'].sum() == c['hinctnta'].isna().sum(), (
    'The two numbers are the wrong way round, or both are the same. People whose income is missing get 1, the others 0. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print('Task 4: income_missing is correct.')

# %% [markdown] task-4
# Now compare the age groups. `groupby('agegroup')` divides the respondents into the four groups, and `agg` calculates three things for each: the number of respondents, the number of missing incomes, and the percentage. `observed=True` means "show only groups that occur in the data". People with no recorded age are left out.

# %% task-4
by_age = c.groupby('agegroup', observed=True)['income_missing'].agg(
    respondents='size', missing='sum', percent='mean')
by_age['percent'] = (by_age['percent'] * 100).round(1)
by_age

# %% [markdown] task-4
# Before you read the percentages, look at the column `missing`. If a group has fewer than about 10 missing answers, two or three people more or less would change its percentage a lot. Do not build a conclusion on such a group.
#
# The next table divides the same percentages by reason. In each row the numbers add up to 100.

# %% task-4
reason = c['hinctnta_miss'].astype(object).fillna('answered')
by_reason = pd.crosstab(c['agegroup'], reason, normalize='index') * 100
by_reason.round(1)

# %% [markdown] task-4 student
# Answer in two or three sentences:
#
# 1. Does the share of missing incomes differ between age groups by more than a few percentage points? Is MCAR credible?
# 2. Do refusals and "don't know" follow the same pattern across the age groups?
#
# *Your answer:*

# %% [markdown] task-4 solution
# **Answer.** The share of missing incomes differs clearly: 19.4% among people aged 15 to 29, and between 6.6% and 10.7% in the older groups. Each group has several hundred respondents and more than 40 missing answers, so MCAR is not credible. The two reasons follow opposite patterns: "don't know" is most common in the youngest group, while refusals become more common with age. A single count of missing answers would hide this.

# %% [markdown] task-4
# The table shows that missing income is related to age. It cannot show whether it is also related to **income itself**, because the incomes you would need are the missing ones. MAR and MNAR therefore cannot be told apart from the data. Which of them you assume is an argument, not a result (Reading R1.3, Section 3).

# %% [markdown] task-5
# ## Task 5. How far do weights change the picture?
#
# So far you have described respondents. For a statement about the **population** you need a weight. The file has four:
#
# | Variable | What it corrects |
# |---|---|
# | `dweight` | unequal chances of selection only |
# | `pspwght` | unequal chances of selection, and differences between the sample and the population in age, gender, education and region |
# | `pweight` | differences in population size between countries; the same number for everyone in a country |
# | `anweight` | `pspwght` multiplied by `pweight`; recommended by the ESS for all analyses |
#
# Write the name of the weight you will use, between the quotation marks.
#
# <details><summary><b>Hint</b></summary>
#
# The weight must correct for the fact that some groups take part in the survey less often than others. If you are not sure, take the one that the ESS recommends for all analyses.
#
# </details>

# %% task-5
WEIGHT = 'anweight'  #? WEIGHT = '___'  # FILL IN: dweight, pspwght, pweight or anweight

# %% task-5 check
NOT_ENOUGH = {
    'dweight': 'dweight corrects only for unequal chances of selection. Groups that take part less often stay under-represented.',
    'pweight': 'pweight is the same for everyone in one country, so it would change nothing here.'}
assert WEIGHT in ('anweight', 'pspwght'), (
    NOT_ENOUGH.get(WEIGHT, f'"{WEIGHT}" is not one of the four weights in the table above.')
    + ' Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print('Task 5: you use', WEIGHT + '.',
      'Within one country pspwght and anweight give the same percentages.')

# %% [markdown] task-5
# Now compare two distributions of satisfaction with democracy: without and with the weight. Nothing to fill in. What the cell does:
#
# 1. `pd.cut` divides the scale from 0 to 10 into five bands, as in Video 1.3.3, so that the table is easier to read.
# 2. The function `weighted_pct` keeps respondents with a valid answer, adds up their **weights** in each band, and turns the sums into percentages.
# 3. `value_counts(normalize=True)` does the same without weights: it counts each respondent once.
# 4. The column `difference` is the weighted percentage minus the unweighted one, in percentage points.

# %% task-5
c['stfdem5'] = pd.cut(c['stfdem'], bins=[-1, 2, 4, 5, 7, 10],
                      labels=['0-2', '3-4', '5', '6-7', '8-10'])

def weighted_pct(data, var, weight):
    """Weighted percentage distribution of var, valid answers only."""
    valid = data.dropna(subset=[var])
    totals = valid.groupby(var, observed=True)[weight].sum()
    return totals / totals.sum() * 100

def compare(var):
    """Unweighted and weighted percentages of var, side by side."""
    table = pd.DataFrame({
        'unweighted_%': c[var].value_counts(normalize=True).sort_index() * 100,
        'weighted_%': weighted_pct(c, var, WEIGHT)})
    table['difference'] = table['weighted_%'] - table['unweighted_%']
    return table.round(1)

compare('stfdem5')

# %% [markdown] task-5
# Differences below one percentage point are common, and in some countries all of them are that small. That is a result too: for this variable the weights hardly matter.
#
# **Where do the differences come from?** Often from education, because in many countries people with higher education take part in surveys more often. The next cell makes a simple variable from `eisced`, the highest level of education: codes 5, 6 and 7 are *higher*, codes 1 to 4 are *up to secondary*. The code 55 ("other") becomes missing. In Lesson 1.4 you will build a more detailed version yourself.
#
# The first table compares education without and with the weight. The second shows how satisfied each education group is; each row adds up to 100.

# %% task-5
c['education'] = c['eisced'].map({1: 'up to secondary', 2: 'up to secondary', 3: 'up to secondary', 4: 'up to secondary',
                                  5: 'higher', 6: 'higher', 7: 'higher'})
print(compare('education'))

pd.crosstab(c['education'], c['stfdem5'], normalize='index').mul(100).round(1)

# %% [markdown] task-5 student
# Explain the comparison to your colleagues in two or three sentences:
#
# 1. Which band changes most, and in which direction?
# 2. Is higher education over- or under-represented among the respondents? A **negative** difference in the row *higher* means that it was over-represented and the weight reduces its influence.
# 3. Can this explain the change in satisfaction with democracy? Compare the two rows of the second table.
#
# *Your answer:*

# %% [markdown] task-5 solution
# **Answer.** The largest change is in the band 6 to 7: 28.3% without weights and 25.2% with weights. People with higher education are strongly over-represented: they are 48.4% of the respondents and 36.6% after weighting. They are also more satisfied with democracy than others: 65.4% of them choose 6 or more, compared with 49.7% of the others. When the weight reduces their influence, the upper bands become smaller and the lower ones larger. Education can therefore explain much of the change, though the weights also correct for age, gender and region.

# %% [markdown] task-6
# ## Task 6. Write a documentation entry
#
# A documentation entry tells the reader what is missing, what you assume about it, and what you decided. The module assignment asks for two such entries; here you write the first, for household income. Nothing new has to be calculated. The next cell prints the numbers you need.

# %% task-6
row = miss_table.loc['hinctnta'].round(1)
print(f'Country: {COUNTRY}, respondents: {len(c)}')
print('Missing on hinctnta, % of all respondents:', row.to_dict())
print('Missing by age group, %:', by_age['percent'].to_dict())

# %% [markdown] task-6
# Double-click the next cell to edit it, and replace the dots. Reading R1.3, Section 6, has an example.
#
# - **Assumed mechanism:** say whether MCAR is credible, and why you assume MAR or cannot exclude MNAR. There is no single correct answer; the reason matters.
# - **Decision:** for example, keep the variable and report results for people who gave an answer, stating how many did not. Do not simply delete respondents without saying so.
# - **Consequence:** which people will be under-represented in every result that uses income?

# %% [markdown] task-6 student
# > **Variable:** `hinctnta` (household income decile), country ...
# >
# > **Missing:** ...% in total. Refusal ...%, don't know ...%, no answer ...%.
# >
# > **Pattern:** ...
# >
# > **Assumed mechanism:** ...
# >
# > **Decision:** ...
# >
# > **Consequence:** ...

# %% [markdown] task-6 solution
# > **Variable:** `hinctnta` (household income decile), country DE.
# >
# > **Missing:** 10.4% in total. Refusal 5.8%, don't know 4.5%, almost no "no answer".
# >
# > **Pattern:** the share is highest among people aged 15 to 29 (19.4%, mostly "don't know") and lies between 6.6% and 10.7% in the older groups, where refusals prevail.
# >
# > **Assumed mechanism:** not MCAR, because the share depends on age. For "don't know", MAR given age is plausible: many young people may simply not know the income of the household they live in. For refusals MNAR cannot be excluded, because the wish not to answer may depend on income itself.
# >
# > **Decision:** the variable is kept. Descriptive results are reported for respondents who gave their income, with the share of missing answers stated. The variable is a candidate for imputation (Lesson 2.4).
# >
# > **Consequence:** results that use income under-represent people under 30.

# %% [markdown] optional
# ## Optional: an automated report
#
# The library `fg-data-profiling` (Video 1.3.4) describes a whole table in one step. You can skip this section; nothing later depends on it.
#
# The report is switched off. To create it, change `False` to `True` and run the cell. In Colab it first installs the library, which can take a minute or two.
#
# **Protect the respondents.** By default such a report also prints rows of the table, that is, answers of individual people. The options `samples=None` and `duplicates=None` switch this off. Keep them whenever you work with survey data, above all if you share the notebook. The library also sends usage statistics (not your data table) to its authors; the line with `NO_ANALYTICS` switches this off.

# %% optional
RUN_REPORT = False                                 # change to True to create the report

if RUN_REPORT:
    if 'google.colab' in sys.modules:
        # %pip install -q fg-data-profiling==4.20.0
        pass
    import os
    os.environ['YDATA_PROFILING_NO_ANALYTICS'] = 'True'     # no usage statistics to the authors of the library
    from data_profiling import ProfileReport
    report = ProfileReport(c[VARS], title=f'Data profile: {COUNTRY}', minimal=True,
                           samples=None, duplicates=None)   # no rows of individual respondents
    # show the report in a frame of its own, below this cell
    from html import escape
    from IPython.display import HTML, display
    display(HTML(f'<iframe srcdoc="{escape(report.to_html())}" width="100%" height="700"></iframe>'))

# %% [markdown] optional
# The report reads numbers without the codebook. Here the missing-value codes are already gone, so it does not take 77 or 88 for answers. It still treats `vote` as a number or a category without knowing what the codes mean, and it does not use weights. Take it as a list of questions, not as a result.

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).
#
# The check looks at the calculations. It cannot read your text, so check yourself that your answers in Tasks 3, 4 and 5 and the entry in Task 6 are written.

# %% completion
assert set(c['cntry']) == {COUNTRY}, (
    'You changed the country, but some cells still use the old one. Restart the runtime and run all cells.')
assert len(miss_table) == len(VARS), 'The table of missing answers is incomplete. Run Task 2 again.'
assert by_age['missing'].sum() <= c['income_missing'].sum(), 'Run Task 4 again.'
assert abs(compare('stfdem5')['weighted_%'].sum() - 100) < 0.5, 'Run Task 5 again.'
print('Lab M1L3 is complete.')

# %% [markdown] completion
# **What to take from this lab.** You have the first part of a country data profile: the sample, the missing answers by reason, their relation to age, and the effect of weights. Keep the notebook; you will use it in the module assignment.
#
# **Limits.** The profile covers one country and six variables. The differences between groups have no measure of uncertainty yet; that comes in Lesson 1.6. The original file has not been changed, and this lab saves no new data file: Lab M1L4 starts from the same file as this one.
