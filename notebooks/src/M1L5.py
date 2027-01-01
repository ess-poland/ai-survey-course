"""Lab M1L5: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M1L5 — Trust in Politicians in Central Europe
#
# **Research problem.** How is trust in politicians distributed in Hungary, Poland, Slovenia and Slovakia? How do the country means compare once their uncertainty is shown? And how has the level changed across ESS rounds in two of these countries? You answer with three figures that could go into a publication, each with a caption and alternative text.
#
# **Estimated time:** 60 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** You need two files:
#
# 1. The file you saved in Lab M1L4 (`ess_clean.parquet`). If you skipped that lab, the file from Lab M1L2 (`ess_clean_step1.parquet`) is enough here; the notebook finds it by itself.
# 2. For Task 4 only: a file with several ESS rounds, saved as `ess_multiround.sav` in the folder `data/raw`. The Data Annex explains what to select on the ESS Data Portal. If you do not have this file, you can still do Task 4: the notebook then uses a small table of country means supplied with the course.

# %% include how-to-work

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself. Titles, captions and alternative texts are examples: yours can be worded differently and still be correct.*

# %% course-config

# %% [markdown]
# ## Setup
#
# The next cells prepare storage and paths, record library versions, and open your data.
#
# The table is stored under the name `clean`. It has one row per respondent. Missing answers are empty (`NaN`).

# %% include setup

# %% include versions

# %% data
import numpy as np
import pandas as pd

STEP1, STEP2 = CLEAN / 'ess_clean_step1.parquet', CLEAN / 'ess_clean.parquet'   # from Labs M1L2 and M1L4

if DATA_SOURCE == 'synthetic':
    try:
        import course_tools
    except ImportError:                     # Google Colab: install the course helpers
        # %pip install -q --no-deps "git+https://github.com/{COURSE_OWNER}/{COURSE_REPO}@{COURSE_RELEASE}"
        pass
    from course_tools import write_synthetic_step1
    write_synthetic_step1(STEP1, COURSE_OWNER, COURSE_REPO, COURSE_RELEASE)
    print('You are running this notebook on synthetic data. The file has the structure of ESS data '
          'but random content. The code runs; the results have no substantive meaning.')
DATA_FILE = STEP2 if STEP2.exists() else STEP1
if not DATA_FILE.exists():
    raise FileNotFoundError(f'Neither {STEP2.name} nor {STEP1.name} is in {CLEAN}. Run Lab M1L2 to the end first. '
                            'In Binder, run Lab M1L2 in the same session, or upload the file you saved from it.')
clean = pd.read_parquet(DATA_FILE)
print('Data file:', DATA_FILE.name)
print('Respondents and columns:', clean.shape)

# %% include gap-check

# %% [markdown] task-1
# ## Task 1. Load the course style and choose the countries
#
# ### 1a. The style sheet
#
# Nothing to fill in. Matplotlib is the library that draws the charts. This cell tells it once how every figure should look: size, fonts, grid lines, colours. The reasons for each choice are in Reading R1.5.
#
# - `COURSE_STYLE` is a list of settings, each with a name and a value. `plt.rcParams.update(...)` switches them on.
# - `PALETTE` holds colours, written as codes such as `#0072B2`. They stay distinguishable for most people with a colour-vision deficiency.
# - `MARKERS` and `LINESTYLES` hold shapes of points and kinds of lines. You will need them in Task 4.
# - `DIVERGING_5` holds five colours for an ordered scale: orange for low trust, grey for the middle, blue for high trust.
# - `save_figure` saves a figure in two formats: PNG, an image for the screen and for the greyscale test, and PDF, which stays sharp at any size and suits print.

# %% task-1
import matplotlib.pyplot as plt

COURSE_STYLE = {
    'figure.figsize': (7, 4.5),            # inches
    'figure.dpi': 110,                     # on screen
    'savefig.dpi': 300,                    # print resolution
    'savefig.bbox': 'tight',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.titlelocation': 'left',
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'legend.frameon': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.grid.axis': 'x',
    'axes.axisbelow': True,                # grid lines behind the data
    'grid.color': '#D9D9D9',
    'grid.linewidth': 0.6,
    'lines.linewidth': 1.8,
    'lines.markersize': 6,
}
plt.rcParams.update(COURSE_STYLE)

PALETTE = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
LINESTYLES = ['-', '--', '-.', ':']
DIVERGING_5 = ['#D55E00', '#F2B48C', '#BFBFBF', '#8DBFE0', '#0072B2']

def save_figure(fig, name):
    """Save a figure in the folder outputs, as PNG and as PDF."""
    for ending in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ending}')
    print('Saved:', f'{name}.png and {name}.pdf')

print('Course style: on')

# %% [markdown] task-1
# ### 1b. The countries
#
# Nothing to fill in. The lab compares four neighbouring countries: Hungary (`HU`), Poland (`PL`), Slovenia (`SI`) and Slovakia (`SK`). The answer key is written for them. When you have finished, you can come back, put other country codes in the list, and run the notebook again.
#
# `isin(COUNTRIES)` asks of every row whether its country is on the list, and the square brackets keep the rows for which the answer is yes. The new table is called `c`.

# %% task-1
COUNTRIES = ['HU', 'PL', 'SI', 'SK']
NAMES = {'HU': 'Hungary', 'PL': 'Poland', 'SI': 'Slovenia', 'SK': 'Slovakia'}   # names for the figures
if DATA_SOURCE == 'synthetic':
    COUNTRIES = ['AT', 'CZ', 'HU', 'PL']               # the synthetic file has other countries

absent = set(COUNTRIES) - set(clean['cntry'])
assert not absent, f'Not in your file: {sorted(absent)}. Codes in the file: {sorted(clean["cntry"].unique())}'
c = clean[clean['cntry'].isin(COUNTRIES)].copy()
c['country'] = c['cntry'].replace(NAMES)               # a country without a name keeps its code
print(c.groupby('country')['trstplt'].agg(respondents='size', answered='count'))

# %% [markdown] task-2
# ## Task 2. Figure 1: how are the answers distributed?
#
# The question asks how much people personally trust politicians, from 0 (no trust at all) to 10 (complete trust).
#
# ### 2a. Five bands
#
# Eleven answers are too many for one bar, so you first combine them into five ordered bands. 5 is the middle of the scale and stays on its own. `pd.cut` does this: each band starts just above one number in `bins` and ends at the next, so `[-1, 1, 4, ...]` gives 0–1, then 2–4, and so on.
#
# The first table counts respondents in each band. Look for small numbers: a percentage based on fewer than about 10 people is not reliable.

# %% task-2
c['band'] = pd.cut(c['trstplt'], bins=[-1, 1, 4, 5, 8, 10],
                   labels=['0–1', '2–4', '5', '6–8', '9–10'])
pd.crosstab(c['country'], c['band'])

# %% [markdown] task-2
# ### 2b. Weighted percentages
#
# The figure describes the populations of the countries, not only the people interviewed, so the percentages must be weighted. Fill in the gap with the name of a weight that makes each national sample resemble the population of its country:
#
# | Variable | What it corrects |
# |---|---|
# | `dweight` | only the unequal chances of being selected for the sample |
# | `pweight` | only the size of countries; it is the same for everyone in a country |
# | `anweight` | selection, differences between sample and population, and the size of countries |
#
# What the rest of the cell does: `values` and `aggfunc='sum'` add up the weights in each cell of the table instead of counting people; `normalize='index'` makes each row (each country) add up to 1, and `* 100` turns this into percentages.
#
# <details><summary><b>Hint</b></summary>
#
# Among people who agree to be interviewed, some groups, such as people with higher education, are often over-represented. Which of the three weights corrects for this? It is the weight you used in Lab M1L4, Task 2. Write its name between the quotation marks.
#
# </details>

# %% task-2
WEIGHT = 'anweight'  #? WEIGHT = '___'  # FILL IN: dweight, pweight or anweight

pct = pd.crosstab(c['country'], c['band'], values=c[WEIGHT], aggfunc='sum', normalize='index') * 100
pct = pct.fillna(0)
pct['below 5'] = pct['0–1'] + pct['2–4']
pct['above 5'] = pct['6–8'] + pct['9–10']
pct = pct.sort_values('below 5')                       # an informative order, not the alphabet
pct.round(1)

# %% task-2 check
assert WEIGHT in ('anweight', 'pspwght'), (            # within one country both give the same percentages
    f'With "{WEIGHT}" the percentages do not describe the populations: this weight does not correct for groups that are '
    'over-represented among the respondents. Choose another weight in the cell above, RUN THAT CELL, and only then run this one.')
assert np.allclose(pct['below 5'] + pct['5'] + pct['above 5'], 100), 'Each row should add up to 100. Run the cell above again.'
print('Task 2b: the percentages are weighted correctly.')

# %% [markdown] task-2
# Compare the last two columns. They show on which side of the middle more people stand. This comparison is what Figure 1 should make visible.
#
# ### 2c. A title that states the finding
#
# A good title says **what the figure shows**, not what the variable is called. Example on another topic: "Younger people use the internet more often than older people", not "Internet use by age".
#
# Write one sentence, based on the columns `below 5` and `above 5`. Many different sentences are correct. Keep yours under about 75 characters, so that it fits above the figure. You can start from this pattern and complete it: "In ... countries, ... trust in politicians is more common than ... trust".
#
# The next cell shows your title with two questions. Python cannot judge whether the title is good, so answer them yourself. A long title can still be only a topic: "Trust in politicians, from no trust to complete trust" names the scale but says nothing about the result.
#
# <details><summary><b>Hint</b></summary>
#
# Is `below 5` larger than `above 5` in every country, in some, or in none? Your sentence answers this question. Use words such as "low trust" and "high trust", not the names of the columns.
#
# </details>

# %% task-2
TITLE_1 = 'In all four countries, low trust in politicians outweighs high trust'  #? TITLE_1 = '___'  # FILL IN: the finding, in one sentence

# %% task-2 check
def check_title(title, task):
    """Show the title with questions to answer. Python cannot judge whether a title is a good one."""
    print(f'{task}, your title: {title}')
    if len(title.split()) < 5 or 'trstplt' in title:
        print('This is very short or contains the name of the variable, so it is probably a topic, not a finding.')
    print('Ask yourself:')
    print('  1. Does it say what is larger, smaller or different, and in which countries?')
    print('  2. Does it agree with the numbers?')
    print('Topic:   "Internet use by age, from never to every day"')
    print('Finding: "Younger people use the internet more often than older people"')
    print('If yours is a topic, write a new title in the cell where you defined it, and run that cell again.')

check_title(TITLE_1, 'Task 2')

# %% [markdown] task-2
# ### 2d. Draw the figure
#
# Nothing to fill in. This is a **diverging stacked bar**: each country has one bar, and the bars are shifted so that the middle of band 5 lies at zero. Low trust extends to the left, high trust to the right.
#
# 1. `fig, ax = plt.subplots()` creates an empty figure (`fig`) with one pair of axes (`ax`).
# 2. `left` is the place where each bar starts: as far left of zero as the two low bands plus half of band 5.
# 3. The loop `for band, colour in zip(...)` goes through the five bands together with their colours. Each time it draws one piece of every bar (`ax.barh`) and moves the starting place to the end of that piece.
# 4. `ax.bar_label` writes the percentage inside each piece, so the reader does not depend on colour alone. Pieces under 4% are too narrow for a number.
# 5. The line with `set_major_formatter` removes the minus signs from the axis: there are no negative percentages.

# %% task-2
bands = ['0–1', '2–4', '5', '6–8', '9–10']

fig, ax = plt.subplots(figsize=(7, 3.6))
left = -(pct['0–1'] + pct['2–4'] + pct['5'] / 2)       # the middle of band 5 lies at zero
for band, colour in zip(bands, DIVERGING_5):
    bars = ax.barh(pct.index, pct[band], left=left, color=colour, edgecolor='white', label=band)
    ax.bar_label(bars, labels=[f'{v:.0f}' if v >= 4 else '' for v in pct[band]], label_type='center',
                 color='white' if colour == '#0072B2' else 'black', fontsize=9)
    left = left + pct[band]
ax.axvline(0, color='black', linewidth=0.8, zorder=0.9)  # zorder: behind the bars, so that it does not cross the numbers
ax.set_xlim(left=ax.get_xlim()[0] - 3)                 # some space at the left end
ax.xaxis.set_major_formatter(lambda value, position: f'{abs(value):.0f}')
ax.set(title=TITLE_1, xlabel='Weighted per cent of answers, counted from the middle of band 5')
ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.2),
          title='Trust in politicians: 0 = no trust at all, 10 = complete trust')
save_figure(fig, 'm1l5_figure1')
plt.show()

# %% [markdown] task-2
# **How to read it.** The further a bar extends to the left, the more people chose an answer below 5. The country with the largest share of low trust is at the top.
#
# ### 2e. Caption and alternative text
#
# A **caption** stands below the figure and makes it understandable without the rest of the text. **Alternative text** is read aloud to people who cannot see the figure. Both are needed for every figure in this lab. Write them now, while you remember the figure, or come back in Task 6.
#
# To edit the next cell, double-click it. Replace everything in square brackets, including the brackets, then press Shift+Enter.

# %% [markdown] task-2 student
# **Figure 1.** [The finding in one sentence.] [What is plotted: weighted percentages of which answers, in which population.] [Name of the weight.] Source: European Social Survey, [round and edition from the Data Annex]; own calculations.
#
# **Alt text:** [Type of chart and what is compared.] [The main pattern, with two or three numbers.]

# %% [markdown] task-2 solution
# **Figure 1. In all four countries, low trust in politicians outweighs high trust.** Weighted percentages of answers to the question on trust in politicians (0 "no trust at all" to 10 "complete trust"), combined into five bands; residents aged 15 and over. Analysis weight `anweight`. Source: European Social Survey, round and edition as given in the Data Annex; own calculations.
#
# **Alt text:** Diverging stacked bars of trust in politicians in four countries. Everywhere more people answer below the midpoint than above it: 71 against 12 per cent in Poland, 69 against 15 in Slovenia, 57 against 25 in Slovakia, and 52 against 30 in Hungary.

# %% [markdown] task-3
# ## Task 3. Figure 2: how do the country means compare?
#
# ### 3a. Means with confidence intervals
#
# Each mean comes from a sample, so it is uncertain. A 95% confidence interval shows how uncertain. In the ESS it has to take into account the weights and the way people were sampled: in strata (`stratum`) and in groups of nearby addresses, called primary sampling units (`psu`).
#
# The function `country_means` does this for you. Nothing to fill in, and you do not need to follow every line; Lesson 1.6 explains the method. What it does:
#
# 1. Codes of strata and sampling units can repeat between countries. The function puts the country in front of each code, so that they are not mixed up.
# 2. `TaylorEstimator` from the library `samplics` calculates the weighted mean and its interval for each country (`domain`).
# 3. `SinglePSUEst.skip` deals with a few strata in which only one sampling unit is left after missing answers are removed. Without it the function would stop with an error (see the Data Annex).

# %% task-3
from samplics.estimation import TaylorEstimator
from samplics.utils.types import PopParam, SinglePSUEst

def country_means(data, var):
    """Weighted mean of var in each country, with a design-based 95% confidence interval."""
    est = TaylorEstimator(PopParam.mean)
    est.estimate(y=data[var], samp_weight=data['anweight'],
                 stratum=data['cntry'] + '_' + data['stratum'].astype(str),
                 psu=data['cntry'] + '_' + data['psu'].astype(str),
                 domain=data['country'], remove_nan=True,
                 single_psu=SinglePSUEst.skip)
    return pd.DataFrame({'mean': est.point_est, 'low': est.lower_ci, 'high': est.upper_ci})

means = country_means(c, 'trstplt')
means.round(2)

# %% [markdown] task-3
# `mean` is the estimate; `low` and `high` are the two ends of its interval.
#
# ### 3b. Order and overlap
#
# In which order should the countries appear? Alphabetical order hides the pattern. Order them by the value the figure is about. Write the name of a column of the table above in the gap: `mean`, `low` or `high`.
#
# The second part of the cell takes each pair of neighbours in this order and checks whether their intervals overlap.
#
# <details><summary><b>Hint</b></summary>
#
# The figure answers the question "How do the country **means** compare?". The ends of the intervals also depend on the size and design of each sample.
#
# </details>

# %% task-3
ORDER_BY = 'mean'  #? ORDER_BY = '___'  # FILL IN: mean, low or high

m = means.sort_values(ORDER_BY)
for lower, higher in zip(m.index[:-1], m.index[1:]):
    answer = 'overlap' if m.loc[higher, 'low'] <= m.loc[lower, 'high'] else 'do not overlap'
    print(f'{lower} and {higher}: the intervals {answer}')

# %% task-3 check
assert ORDER_BY == 'mean', (
    f'The countries are ordered by "{ORDER_BY}". The figure compares means, so order them by the mean. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
assert ((m['low'] < m['mean']) & (m['mean'] < m['high'])).all()
print('Task 3b: the order is correct.')

# %% [markdown] task-3
# How to use the result:
#
# - **The intervals do not overlap:** the difference between the two means is statistically significant.
# - **The intervals overlap:** the figure does not settle the question. The difference may still be significant; you would have to test it directly, which you will learn in Lesson 1.6. Do not write that one country is higher, and do not write that the two are equal.
#
# ### 3c. Title and figure
#
# Write a title that states the finding and claims no more than the intervals allow.
#
# <details><summary><b>Hint</b></summary>
#
# Name only differences between countries whose intervals do not overlap. You can also compare groups of countries: "Trust is higher in A and B than in C and D".
#
# </details>

# %% task-3
TITLE_2 = 'Trust is higher in Hungary and Slovakia than in Slovenia and Poland'  #? TITLE_2 = '___'  # FILL IN: the finding, in one sentence

# %% task-3 check
check_title(TITLE_2, 'Task 3')

# %% [markdown] task-3
# Nothing to fill in below. `ax.errorbar` draws each mean as a point and its interval as a horizontal line. `xerr` needs the **distances** from the mean to the two ends of the interval, which is why the cell subtracts. The country with the highest mean is at the top. The axis does not start at zero; for points this is acceptable, for bars it would not be.

# %% task-3
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.errorbar(m['mean'], m.index, xerr=[m['mean'] - m['low'], m['high'] - m['mean']],
            fmt='o', color=PALETTE[0], capsize=3)
ax.margins(y=0.15)                                     # some space above and below the points
ax.set(title=TITLE_2, xlabel='Mean trust in politicians (0–10), weighted, with 95% confidence interval')
save_figure(fig, 'm1l5_figure2')
plt.show()

# %% [markdown] task-3 student
# In one or two sentences: for which neighbouring countries do the intervals overlap, and what can you **not** conclude about them?
#
# *Your answer:*

# %% [markdown] task-3 solution
# **Answer.** The intervals of Slovakia (3.57 to 3.99) and Hungary (3.96 to 4.28) overlap slightly. The figure therefore does not show that trust is higher in Hungary than in Slovakia, and it does not show that it is the same; a direct test is needed. The intervals of Poland (2.75 to 3.03) and Slovenia (3.04 to 3.30) lie very close to each other but do not overlap.

# %% [markdown] task-3
# Now write the caption and the alternative text for Figure 2. In this caption you must also say what the horizontal lines are.

# %% [markdown] task-3 student
# **Figure 2.** [The finding in one sentence.] [What is plotted: which statistic, which variable with its scale, which population.] [Name of the weight.] [What the horizontal lines show.] Source: European Social Survey, [round and edition from the Data Annex]; own calculations.
#
# **Alt text:** [Type of chart and what is compared.] [The main pattern, with two or three numbers.] [Which intervals overlap.]

# %% [markdown] task-3 solution
# **Figure 2. Trust in politicians is higher in Hungary and Slovakia than in Slovenia and Poland.** Weighted means of trust in politicians (0 "no trust at all" to 10 "complete trust"), residents aged 15 and over. Analysis weight `anweight`. Horizontal lines show design-based 95% confidence intervals. Source: European Social Survey, round and edition as given in the Data Annex; own calculations.
#
# **Alt text:** Dot plot with confidence intervals of mean trust in politicians in four countries. The means are 4.1 in Hungary, 3.8 in Slovakia, 3.2 in Slovenia and 2.9 in Poland, all below the midpoint of 5. The intervals of Hungary and Slovakia overlap slightly.

# %% [markdown] task-4
# ## Task 4. Figure 3: how has trust changed across rounds?
#
# ### 4a. Open the file with several rounds
#
# Nothing to fill in. The cell does one of two things and tells you which:
#
# - If `data/raw/ess_multiround.sav` exists, it reads the columns it needs. A file with all ESS variables is very large, and reading it can take a few minutes; a file with selected variables opens in seconds.
# - If the file does not exist, it opens a table of weighted country means supplied with the course. The table contains only results, no answers of individual people.
#
# `where(... between(0, 10))` keeps only real answers and turns everything else, such as codes for "refusal", into missing values.

# %% task-4
import pyreadstat

MULTI_FILE = RAW / 'ess_multiround.sav'
NEEDED = ['cntry', 'essround', 'trstplt', 'pspwght']

if DATA_SOURCE == 'synthetic':
    from course_tools import write_synthetic_multiround
    write_synthetic_multiround(MULTI_FILE)

if MULTI_FILE.exists():
    _, meta = pyreadstat.read_sav(MULTI_FILE, metadataonly=True)
    lacking = [v for v in NEEDED if v not in meta.column_names]
    assert not lacking, (f'The file {MULTI_FILE.name} does not contain {lacking}. Download it again with these variables '
                         '(see the Data Annex), or rename it, and the notebook will use the table supplied with the course.')
    multi, _ = pyreadstat.read_sav(MULTI_FILE, usecols=NEEDED)
    multi['trstplt'] = multi['trstplt'].where(multi['trstplt'].between(0, 10))
    print('Your own file is used. Rounds:', multi['essround'].astype(int).sort_values().unique().tolist())
else:
    multi = None
    table = Path('../../data/aggregates/trust_by_round.csv')        # Binder or local copy of the course
    if not table.exists():                                          # Google Colab
        table = f'https://raw.githubusercontent.com/{COURSE_OWNER}/{COURSE_REPO}/{COURSE_RELEASE}/data/aggregates/trust_by_round.csv'
    course_table = pd.read_csv(table)
    print('There is no file', MULTI_FILE.name, 'in data/raw. The table of means supplied with the course is used instead.')

# %% [markdown] task-4
# ### 4b. Means by round, with the gaps left open
#
# Nothing to fill in. The lab uses two countries: Hungary, which took part in every round, and Slovakia, which did not.
#
# 1. `weighted_mean` is the function you wrote in Lab M1L4.
# 2. `groupby(['cntry', 'essround'])` divides the respondents by country and round, and `apply` calculates the weighted mean in each group. `unstack('cntry')` puts rounds in rows and countries in columns.
# 3. `reindex(range(...))` adds a row for every round in the range. Where a country has no data, the cell stays empty (`NaN`).
#
# **Why `pspwght` here?** In files with several rounds `anweight` is empty in some early rounds, and those rounds would look as if the country had not taken part. Within one country and one round `pspwght` and `anweight` give the same mean.

# %% task-4
TREND_COUNTRIES = ['HU', 'SK']
if DATA_SOURCE == 'synthetic':
    TREND_COUNTRIES = ['HU', 'CZ']

def weighted_mean(x, w):
    """Weighted mean of x with weights w, ignoring missing x."""
    ok = x.notna() & w.notna()
    return np.sum(w[ok] * x[ok]) / np.sum(w[ok])

if multi is not None:
    two = multi[multi['cntry'].isin(TREND_COUNTRIES)]
    trend = two.groupby(['cntry', 'essround'])[['trstplt', 'pspwght']].apply(
        lambda g: weighted_mean(g['trstplt'], g['pspwght'])).unstack('cntry')
else:
    trend = course_table.pivot(index='essround', columns='cntry', values='mean')
trend.index = trend.index.astype(int)
trend = trend[TREND_COUNTRIES].reindex(range(trend.index.min(), trend.index.max() + 1))   # missing rounds become NaN
trend.round(2)

# %% [markdown] task-4
# Find the empty cells. They mark rounds without data for that country. Do not fill them in: a line drawn through a missing round would show a value that nobody measured.
#
# ### 4c. Two lines that do not depend on colour
#
# The loop in the next cell draws one line per country. `enumerate` numbers the countries: `i` is 0 for the first and 1 for the second. The two lines already have different colours. A reader without colour vision, or with a black-and-white printout, needs another difference as well.
#
# `MARKERS` and `LINESTYLES` are lists from Task 1. A number in square brackets selects one item, and counting starts at 0: `MARKERS[0]` is a circle, `MARKERS[1]` a square. In both gaps write the same thing. Choose one:
#
# - `0`: the first item of the list, for every country
# - `i`: the item with the number of the current country
#
# Then write a title in the same cell. Look at the table: what happened to trust in one country, or in both?
#
# <details><summary><b>Hint</b></summary>
#
# The two lines should differ. With `0` both would be solid lines with circles. For the title, compare the first value, the lowest value and the last value in a column. Describe large changes only, because this figure shows no confidence intervals.
#
# </details>

# %% task-4
TITLE_3 = 'In Hungary, trust in politicians fell by half and then recovered'  #? TITLE_3 = '___'  # FILL IN: the finding, in one sentence

fig, ax = plt.subplots()
for i, country in enumerate(TREND_COUNTRIES):
    ax.plot(trend.index, trend[country], color=[PALETTE[0], PALETTE[3]][i],
            marker=MARKERS[i],  #? marker=MARKERS[___],  # FILL IN: 0 or i
            linestyle=LINESTYLES[i])  #? linestyle=LINESTYLES[___])  # FILL IN: 0 or i
    last = trend[country].last_valid_index()           # the last round with data: the name goes next to this point
    ax.annotate(NAMES.get(country, country), (last, trend.loc[last, country]),
                xytext=(8, 0), textcoords='offset points', va='center')
ax.set_xticks(trend.index)
ax.grid(axis='y')
ax.set(title=TITLE_3, xlabel='ESS round', ylabel='Mean trust in politicians (0–10), weighted')
save_figure(fig, 'm1l5_figure3')
plt.show()

# %% task-4 check
first, second = ax.lines[0], ax.lines[1]
assert first.get_marker() != second.get_marker() and first.get_linestyle() != second.get_linestyle(), (
    'The two lines differ only in colour, or only in one more feature. Write i in both gaps of the cell above, '
    'RUN THAT CELL, and only then run this one.')
check_title(TITLE_3, 'Task 4')

# %% [markdown] task-4
# **How to read it.** Each point is one round. Where the line breaks, the country has no data for that round. Country names stand next to the lines, so no legend is needed.
#
# **Two warnings before you interpret a trend:**
#
# - **No uncertainty is shown.** The figure has no confidence intervals, to keep the code short. A small difference between two rounds is not evidence of change.
# - **The way of interviewing can change.** In one recent round some countries, among them Poland, replaced the interviewer with a questionnaire that people filled in themselves. People may answer differently when nobody is listening, so a jump in that round can come from the method and not from opinion. This is why the lab compares Hungary and Slovakia, which kept the interviewers. The Data Annex lists the countries.

# %% [markdown] task-4 student
# In one or two sentences: in which rounds is there no value for one of the countries, and what may you say about trust in that country in those rounds?
#
# *Your answer:*
#
# **Figure 3.** [The finding in one sentence.] [What is plotted: which statistic, which variable with its scale, which countries.] [Name of the weight.] [What the breaks in the line mean; that no intervals are shown.] Source: European Social Survey, [rounds, from the Data Annex]; own calculations.
#
# **Alt text:** [Type of chart and what is compared.] [The main pattern, with two or three numbers.] [Where the line breaks.]

# %% [markdown] task-4 solution
# **Answer.** Slovakia has no value in rounds 1, 7 and 8. Nothing can be said about trust in Slovakia in those rounds: the values before and after the break do not show what happened in between.
#
# **Figure 3. In Hungary, trust in politicians fell by half and then recovered.** Weighted means of trust in politicians (0 "no trust at all" to 10 "complete trust") in Hungary and Slovakia, by ESS round; residents aged 15 and over. Post-stratification weight `pspwght`. Breaks in the line mark rounds without data for the country; confidence intervals are not shown. Source: European Social Survey, all rounds listed in the Data Annex; own calculations.
#
# **Alt text:** Line chart of mean trust in politicians in Hungary and Slovakia across eleven ESS rounds. In Hungary the mean falls from 3.9 in the first round to 1.9 in the fourth and rises to 4.1 in the last. In Slovakia it moves between 2.6 and 3.8, with breaks in rounds 1, 7 and 8.

# %% [markdown] task-5
# ## Task 5. The greyscale test
#
# Articles are often printed in black and white. The cell opens each saved figure and shows it without colour: `convert('L')` turns every colour into a shade of grey, and `thumbnail` makes the picture smaller for the screen.
#
# Nothing to fill in. Look at each figure and ask two questions: can I still tell every series apart? Can I read every label?

# %% task-5
from PIL import Image
from IPython.display import display

def greyscale_check(path):
    """Open a saved figure and convert it to greyscale."""
    return Image.open(path).convert('L')

for number in (1, 2, 3):
    picture = greyscale_check(OUT / f'm1l5_figure{number}.png')
    picture.thumbnail((800, 800))
    print('Figure', number)
    display(picture)

# %% [markdown] task-5 student
# For Figures 1 and 3, write in one sentence each what still separates the bands or the lines when colour is gone.
#
# *Your answer:*

# %% [markdown] task-5 solution
# **Answer.** In Figure 1 the two outer bands have similar shades of grey. Their position still separates them: low trust lies left of zero and high trust right of it, and the percentages are written inside. In Figure 3 the lines differ in the shape of the points and in the kind of line, and each has the name of the country next to it. Figure 2 uses one colour only.

# %% [markdown] task-6
# ## Task 6. Review your captions and alternative texts
#
# Go back to the cells below the three figures. If you have not written the texts yet, write them now. Then check each one:
#
# **Caption**
#
# - [ ] It begins with the finding, and the finding agrees with the numbers.
# - [ ] It says what is plotted: the statistic, the variable with its scale, and the population.
# - [ ] It names the weight.
# - [ ] It says what the intervals are (Figure 2) or that they are not shown (Figure 3).
# - [ ] It gives the source, with round and edition.
#
# **Alternative text**
#
# - [ ] It names the type of chart and what is compared.
# - [ ] It states the main pattern with two or three numbers. "A line chart of trust" is not enough.
# - [ ] Somebody who cannot see the figure would learn what the figure is for.

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).
#
# The check looks at the calculations and the saved files. It cannot read your text, so check yourself that no square brackets are left in your captions.

# %% completion
files = [OUT / f'm1l5_figure{n}.{ending}' for n in (1, 2, 3) for ending in ('png', 'pdf')]
not_saved = [f.name for f in files if not f.exists()]
assert not not_saved, f'These files are missing: {not_saved}. Run the cells that draw the figures again.'
assert len(pct) == len(means) == len(COUNTRIES), (
    'You changed the countries, but some cells still use the old ones. Restart the runtime and run all cells.')
print('Figures are in the folder', OUT)
print('Lab M1L5 is complete.')

# %% [markdown] completion
# **What to take from this lab.** You have three figures in the course style, each with a caption and alternative text. You can reuse the code: for another question change the variable, the countries, the scale in the labels, and the titles.
#
# **Limits.** The figures describe answers to one question. Comparing its level between countries assumes that people in all of them understand the question and the scale in the same way; Lesson 2.2 shows how to examine this for a set of questions. Overlapping intervals call for a direct test, which comes in Lesson 1.6.
