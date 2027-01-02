"""Lab M2L3: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M2L3 — Segmenting Attitudes towards Immigration
#
# **Research problem.** Can the people of one country be described by a few profiles of attitudes towards immigration? And is such a description stable enough to use?
#
# You divide respondents in Austria into groups, called **segments**, with the K-Means method. Videos 2.3.3 and 2.3.4 use the same country, so you can compare your results with theirs. The method always returns groups, even when the data contain none. Most of this lab is therefore about checking the result.
#
# **Estimated time:** 50 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** You need the file you saved in Lab M1L4 (`ess_clean.parquet`). If you start the course with this module, run the catch-up notebook first (page "Setup: ESS data" of the course website); it creates the file in about ten minutes.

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
# ## Task 1. Prepare the six questions
#
# ### 1a. Select the respondents
#
# The segments are built from six questions about immigration:
#
# | Variable | Question (shortened) | Scale |
# |---|---|---|
# | `imsmetn` | How many people of the same ethnic group as the majority should be allowed to come? | 1 many, 2 some, 3 a few, 4 none |
# | `imdfetn` | How many people of a different ethnic group? | 1 many, 2 some, 3 a few, 4 none |
# | `impcntr` | How many people from poorer countries outside Europe? | 1 many, 2 some, 3 a few, 4 none |
# | `imbgeco` | Is immigration bad or good for the economy? | 0 bad to 10 good |
# | `imueclt` | Is cultural life undermined or enriched? | 0 undermined to 10 enriched |
# | `imwbcnt` | Does the country become a worse or a better place to live? | 0 worse to 10 better |
#
# Nothing to fill in. What the cell does:
#
# 1. It keeps one country, and only people who answered all six questions. K-Means cannot work with missing values.
# 2. It makes three variables that are **not** used to build the segments: `gender`, `agegroup` and `edu3` (education). You will need them in Task 6. The last two come from Lab M1L4; if your file is the one from Lab M1L2, the cell creates them by the same rules.
# 3. It prints how many people are left, and the lowest and highest answer to each question. The first three must go from 1 to 4, the other three from 0 to 10.

# %% task-1
COUNTRY = 'AT'

ADMIT = ['imsmetn', 'imdfetn', 'impcntr']          # how many people to allow
IMPACT = ['imbgeco', 'imueclt', 'imwbcnt']         # consequences for the country
QUESTIONS = ADMIT + IMPACT

if 'edu3' not in clean:
    levels = {1: 'lower', 2: 'lower', 3: 'medium', 4: 'medium', 5: 'higher', 6: 'higher', 7: 'higher'}
    clean['edu3'] = pd.Categorical(clean['eisced'].map(levels), categories=['lower', 'medium', 'higher'], ordered=True)
if 'agegroup' not in clean:
    clean['agegroup'] = pd.cut(clean['agea'], bins=[14, 29, 49, 69, 120], labels=['15-29', '30-49', '50-69', '70+'])
clean['gender'] = clean['gndr'].map({1: 'man', 2: 'woman'})

in_country = clean[clean['cntry'] == COUNTRY]
s = in_country.dropna(subset=QUESTIONS).copy()
print(f'Respondents in the country: {len(in_country)}, with all six answers: {len(s)} ({100 * len(s) / len(in_country):.0f}%)')
s[QUESTIONS].agg(['min', 'max'])

# %% [markdown] task-1
# ### 1b. Turn three scales round
#
# On the last three questions a high number is a favourable view. On the first three it is the opposite: 4 means "allow none". Before you compare people, all six questions should run in the same direction: **higher = more open to immigration**.
#
# To turn a scale round, you subtract every answer from **the same number**. The result should be:
#
# | Old answer | Calculation | New answer |
# |---|---|---|
# | 1 (allow many) | ? − 1 | 4 |
# | 2 (allow some) | ? − 2 | 3 |
# | 3 (allow a few) | ? − 3 | 2 |
# | 4 (allow none) | ? − 4 | 1 |
#
# Which number stands in place of the question mark? It is the same in all four rows. Write this one number in the gap, without quotation marks.
#
# <details><summary><b>Hint</b></summary>
#
# Take the first row: which number minus 1 gives 4? Then check it in the last row: the same number minus 4 should give 1.
#
# Example with another scale: to turn a scale from 1 to 7 round, you subtract from 8, because 8 − 1 = 7 and 8 − 7 = 1. The number is always one more than the highest answer.
#
# </details>

# %% task-1
REVERSE_FROM = 5  #? REVERSE_FROM = ___  # FILL IN: one number

# %% [markdown] task-1
# The next cell checks your number. If it is correct, the cell makes three new columns with `_r` ("reversed") at the end of the name. The line `for item in ADMIT:` repeats the indented line below it for each of the three questions.

# %% task-1 check
fix = 'Correct the number in the cell above, RUN THAT CELL, and only then run this one.'
assert type(REVERSE_FROM) in (int, float), f'You wrote {REVERSE_FROM!r}. Write one number, without quotation marks or brackets. {fix}'
print(f'Python now remembers: REVERSE_FROM = {REVERSE_FROM}')
for old, wanted in ((1, 4), (2, 3), (3, 2), (4, 1)):
    print(f'  {REVERSE_FROM} - {old} = {REVERSE_FROM - old}   (should be {wanted})')
assert REVERSE_FROM == 5, f'The results above are not the ones you need. Which number minus 1 gives 4? {fix}'

for item in ADMIT:
    s[item + '_r'] = REVERSE_FROM - s[item]
print('Task 1b: correct. All six questions now run in the same direction.')

# %% [markdown] task-1
# ### 1c. Different scales
#
# K-Means puts people together when their answers are **close**. The distance between two people is calculated from the numbers. The next cell shows the **standard deviation** of each question, that is, how widely the numbers are spread. Nothing to fill in.

# %% task-1
ITEMS = [item + '_r' for item in ADMIT] + IMPACT
s[ITEMS].std().round(2).rename('standard deviation')

# %% [markdown] task-1
# Three questions spread about three times more widely than the others, only because their scale has more numbers.
#
# **Standardising** gives every question a mean of 0 and a standard deviation of 1. Should you standardise here? Write one of these words in the gap:
#
# | Word | What the distances are calculated from |
# |---|---|
# | `yes` | standardised answers: each question has a similar influence |
# | `no` | the original numbers: questions with a wider spread have more influence |
#
# <details><summary><b>Hint</b></summary>
#
# Do you have a reason to treat the question about the economy as more important than the question about people of a different ethnic group? See the part of Video 2.3.1 about two scales.
#
# </details>

# %% task-1
STANDARDISE = 'yes'  #? STANDARDISE = '___'  # FILL IN: yes or no

# %% task-1 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
assert STANDARDISE in ('yes', 'no'), f'You wrote "{STANDARDISE}". Write yes or no, in small letters. {fix}'
assert STANDARDISE == 'yes', (
    'With the original numbers, the three questions with answers from 0 to 10 would decide almost alone who belongs together. '
    f'{fix}')

from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(s[ITEMS])       # one row per person, one column per question
w = s['anweight'].to_numpy()                       # the analysis weight
print('Task 1c: correct. The standardised answers are stored under the name X.')

# %% [markdown] task-2
# ## Task 2. Two criteria for the number of segments
#
# K-Means does not tell you how many segments there are: you ask for a number, and it returns that many. The number is called *k*. The cell tries *k* from 2 to 6 and prints two measures.
#
# - **Inertia** says how far people are from the centre of their own segment. It always falls when you add a segment. You look for the point after which it falls more slowly, the "elbow".
# - **Silhouette** says how much closer people are to their own segment than to the nearest other one. 1 means clearly separate groups, 0 means that people lie on the border between groups.
#
# Nothing to fill in. In the code:
#
# - `n_init=10` starts the method from ten random positions and keeps the best result.
# - `random_state` is the **seed**: with the same seed you get the same random positions, so you can repeat the analysis.
# - `sample_weight=w` passes the analysis weight, so that the centres describe the population and not only the respondents.

# %% task-2
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

def segment(k, seed, data=X, weights=w):
    """K-Means with k segments; returns the fitted model."""
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(data, sample_weight=weights)

rows = []
for k in range(2, 7):
    model = segment(k, seed=42)
    rows.append({'k': k, 'inertia': model.inertia_, 'silhouette': silhouette_score(X, model.labels_)})
criteria = pd.DataFrame(rows).set_index('k')
criteria['fall in inertia (%)'] = -100 * criteria['inertia'].pct_change()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, column in zip(axes, ['inertia', 'silhouette']):
    ax.plot(criteria.index, criteria[column], marker='o', color='#0072B2')
    ax.set_ylim(0, 1.1 * criteria[column].max())
    ax.set_xticks(criteria.index)
    ax.set_xlabel('Number of segments (k)')
    ax.set_title(column.capitalize())
fig.tight_layout()
plt.show()
criteria.round({'inertia': 0, 'silhouette': 2, 'fall in inertia (%)': 1})

# %% [markdown] task-2
# **How to read it.** For Austria the table should agree with Video 2.3.3. Notice three things:
#
# - Inertia falls all the time. Look at the last column: after which *k* do the falls become small?
# - The silhouette is highest for two segments. Two segments say little more than "more open" and "less open".
# - All silhouette values are low. People do not form separate groups; their attitudes change gradually, and the segments share borders.

# %% [markdown] task-3
# ## Task 3. Choose the number of segments
#
# ### 3a. Your first choice
#
# The two criteria do not agree, which is normal for attitudes. Choose 3, 4 or 5 segments. There is no single correct answer here, and the notebook accepts all three. In Task 5 you will see whether your choice holds, and you will be able to change it.
#
# <details><summary><b>Hint</b></summary>
#
# Start from the falls in inertia. If adding one more segment brings little, the smaller number is easier to describe.
#
# </details>

# %% task-3
K = 4  #? K = ___  # FILL IN: 3, 4 or 5

# %% task-3 check
assert K in (3, 4, 5), (
    f'You wrote {K!r}. Write the number 3, 4 or 5, without quotation marks. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
print(f'Your first choice: {K} segments. Silhouette: {criteria.loc[K, "silhouette"]:.2f}')

# %% [markdown] task-3
# ### 3b. Write down the reason
#
# One or two sentences: what did inertia suggest, what did the silhouette suggest, and why did you choose this number?

# %% [markdown] task-3 student
# *Your reason:*

# %% [markdown] task-3 solution
# **Example.** The silhouette is highest for two segments (0.35), but two segments only separate more open from less open people. Inertia falls by 15% when the fourth segment is added and by 9% when the fifth is, without a sharp elbow. I start with four segments.

# %% [markdown] task-4
# ## Task 4. Does another seed give the same segments?
#
# K-Means starts from random positions. If another start puts many people in other segments, the segments are a product of chance.
#
# The cell divides the same people ten times, with ten seeds, and compares every pair of results. It does this for 3, 4 and 5 segments, so that you can compare your choice with the others. Nothing to fill in. It can take up to a minute.
#
# The comparison uses the **adjusted Rand index** (ARI). It looks at pairs of people: are two people who are together in one result also together in the other? The numbers of the segments do not matter. 1 means identical results, and about 0 means no more agreement than by chance. As a rough guide, above 0.8 the segments largely return; below 0.5 they do not.

# %% task-4
import itertools

rows = []
for k in (3, 4, 5):
    results = [segment(k, seed).labels_ for seed in range(10)]
    ari = [adjusted_rand_score(a, b) for a, b in itertools.combinations(results, 2)]
    rows.append({'k': k, 'seeds: mean ARI': np.mean(ari), 'seeds: lowest ARI': np.min(ari)})
stability = pd.DataFrame(rows).set_index('k')
stability.round(2)

# %% [markdown] task-4
# **How to read it.** Look at the lowest value, not only at the mean: it shows how different two results can be. Each of these results is already the best of ten starts (`n_init=10`). Video 2.3.4 shows what can happen with a single start.

# %% [markdown] task-5
# ## Task 5. Do other people give the same segments?
#
# ### 5a. Random halves
#
# The second test asks whether the segments depend on who happened to be in the sample. Nothing to fill in. The cell repeats these steps ten times for each number of segments:
#
# 1. It divides the respondents at random into halves A and B.
# 2. It finds segments in each half separately.
# 3. It puts the people of half B into the segments **found in half A**: each person goes to the nearest centre.
# 4. It compares this with the segments that half B found itself.

# %% task-5
rows = []
for k in (3, 4, 5):
    rng = np.random.default_rng(42)                # the same halves for each k
    ari = []
    for _ in range(10):
        order = rng.permutation(len(X))
        A, B = order[:len(X) // 2], order[len(X) // 2:]
        from_A = segment(k, 0, X[A], w[A])
        from_B = segment(k, 0, X[B], w[B])
        ari.append(adjusted_rand_score(from_A.predict(X[B]), from_B.labels_))
    rows.append({'k': k, 'halves: mean ARI': np.mean(ari), 'halves: lowest ARI': np.min(ari)})
stability = stability[[c for c in stability if c.startswith('seeds')]].join(pd.DataFrame(rows).set_index('k'))
stability.round(2)

# %% [markdown] task-5
# **How to read it.** This test is harder to pass than the one with seeds. Segments can return with every seed and still change when half of the people are replaced.
#
# ### 5b. Keep or change your choice
#
# Look at the row with your number, and especially at the last column. Write the number of segments you will use from here on: the same as before or another one. The notebook accepts 3, 4 and 5.
#
# <details><summary><b>Hint</b></summary>
#
# Which number of segments has the highest value in the column "halves: lowest ARI"?
#
# </details>

# %% task-5
K_FINAL = 4  #? K_FINAL = ___  # FILL IN: 3, 4 or 5

# %% task-5 check
assert K_FINAL in (3, 4, 5), (
    f'You wrote {K_FINAL!r}. Write the number 3, 4 or 5, without quotation marks. '
    'Correct it in the cell above, RUN THAT CELL, and only then run this one.')
lowest = stability.loc[K_FINAL, 'halves: lowest ARI']
print(f'First choice: {K}, final choice: {K_FINAL}. Lowest agreement between halves: {lowest:.2f}')
if lowest < 0.5:
    print('Below 0.5: in at least one pair of halves these segments did not return. You can go on, but say so in the report.')
elif lowest < 0.8:
    print('Between 0.5 and 0.8: the broad picture returns, but many people move between segments. Say so in the report.')
else:
    print('0.8 or more: the segments largely return in every pair of halves.')

# %% [markdown] task-5
# ### 5c. Write down the reason
#
# One or two sentences: did you keep your first choice, and which numbers decided?

# %% [markdown] task-5 student
# *Your reason:*

# %% [markdown] task-5 solution
# **Example.** I keep four segments. Across seeds the lowest ARI is 0.98, and across ten pairs of halves the values do not fall below 0.83. With three segments the lowest value between halves is 0.65, and with five it is 0.51.

# %% [markdown] task-6
# ## Task 6. Describe the segments
#
# ### 6a. Put the segments in order
#
# K-Means numbers the segments at random. Nothing to fill in: the cell numbers them again, from **1, the least open**, to the highest number, **the most open**. It uses the average of the six standardised answers. It then prints the size of each segment.

# %% task-6
labels = segment(K_FINAL, seed=42).labels_
openness = pd.Series(X.mean(axis=1)).groupby(labels).mean()          # average openness of each segment
new_number = openness.rank().astype(int)                             # 1 = least open
s['segment'] = new_number.loc[labels].to_numpy()

size = pd.DataFrame({'respondents': s.groupby('segment').size()})
size['% of respondents'] = 100 * size['respondents'] / len(s)
size['% of the population'] = 100 * s.groupby('segment')['anweight'].sum() / s['anweight'].sum()
size.round(1)

# %% [markdown] task-6
# The last column is calculated with the weight. This is the one to report: some groups of people are over-represented among the respondents.
#
# ### 6b. Profiles
#
# Nothing to fill in. The table shows the **weighted median** of each question on its original scale. The median is the middle answer: half of the weight lies at or below it. On the first three questions, remember that **1 means "allow many" and 4 means "allow none"**.
#
# The plot shows the same segments on standardised scales, all running in the direction "higher = more open". Zero is the average respondent.

# %% task-6
def weighted_median(values, weights):
    """The smallest answer at which at least half of the weight is reached."""
    d = pd.DataFrame({'v': values, 'w': weights}).dropna().sort_values('v')
    return d['v'][d['w'].cumsum() >= d['w'].sum() / 2].iloc[0]

profile = pd.DataFrame({q: {number: weighted_median(g[q], g['anweight']) for number, g in s.groupby('segment')}
                        for q in QUESTIONS})
profile.index.name = 'segment'

names = ['same ethnic\ngroup', 'different\nethnic group', 'poorer\ncountries', 'economy', 'cultural life', 'place to live']
styles = [('#0072B2', 'o', '-'), ('#D55E00', 's', '--'), ('#009E73', '^', '-.'), ('#CC79A7', 'D', ':'), ('#333333', 'v', '-')]
fig, ax = plt.subplots(figsize=(9, 4.2))
for number, (color, marker, line) in zip(profile.index, styles):
    members = (s['segment'] == number).to_numpy()
    means = np.average(X[members], axis=0, weights=w[members])
    ax.plot(names, means, color=color, marker=marker, linestyle=line,
            label=f"{number} ({size.loc[number, '% of the population']:.0f}% of the population)")
ax.axhline(0, color='grey', linewidth=0.8)
ax.set_ylabel('Less open  ←  average  →  more open\n(standard deviations)')
ax.set_title('Attitudes towards immigration by segment')
ax.legend(title='Segment', loc='center left', bbox_to_anchor=(1, 0.5))
fig.tight_layout()
plt.show()
profile

# %% [markdown] task-6
# **How to read it.** If the lines do not cross and run almost level, the segments differ mainly in **how** open people are, not in **what** they are open to. The segments are then steps on one scale. Where a line rises or falls, people in that segment answer some questions differently from others.
#
# ### 6c. Outside the six questions
#
# Segments must differ on the questions they were built from, so such differences prove nothing. **External validation** looks at variables that were **not** used: do the segments differ there, and does the difference make sense?
#
# Choose two variables for this check. Write their names in the two gaps:
#
# | Variable | What it holds |
# |---|---|
# | `edu3` | education: lower, medium, higher |
# | `imbgeco` | immigration bad or good for the economy |
# | `agegroup` | age group |
# | `impcntr` | how many people from poorer countries outside Europe to allow |
# | `gender` | man or woman |
#
# <details><summary><b>Hint</b></summary>
#
# The segments were built from these six questions: `imsmetn`, `imdfetn`, `impcntr`, `imbgeco`, `imueclt`, `imwbcnt`. Two of them are in the table above. Choose from the other three variables.
#
# </details>

# %% task-6
OUTSIDE_1 = 'agegroup'  #? OUTSIDE_1 = '___'  # FILL IN: first variable name
OUTSIDE_2 = 'edu3'  #? OUTSIDE_2 = '___'  # FILL IN: second variable name

# %% task-6 check
fix = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
for name, variable in (('OUTSIDE_1', OUTSIDE_1), ('OUTSIDE_2', OUTSIDE_2)):
    assert variable in ('edu3', 'imbgeco', 'agegroup', 'impcntr', 'gender'), (
        f'{name}: "{variable}" is not in the table. Copy a name from its first column. {fix}')
    assert variable not in QUESTIONS, (
        f'{name}: {variable} is one of the six questions that built the segments, so the segments differ on it by construction. {fix}')
assert OUTSIDE_1 != OUTSIDE_2, f'You wrote {OUTSIDE_1} twice. Choose two different variables. {fix}'
print('Task 6c: correct. Neither variable was used to build the segments.')

# %% [markdown] task-6
# Nothing to fill in. The cell shows the weighted distribution of both variables in each segment. Each row adds up to 100%.

# %% task-6
def distribution(variable):
    """Weighted percentages of `variable` within each segment."""
    return 100 * pd.crosstab(s['segment'], s[variable], values=s['anweight'], aggfunc='sum', normalize='index')

for variable in (OUTSIDE_1, OUTSIDE_2):
    print(f'{variable}, % within each segment')
    print(distribution(variable).round(1).to_string(), '\n')

# %% [markdown] task-6
# **How to read it.** Compare the first and the last row. A difference in an understandable direction supports the segments, but does not prove that separate groups exist. Any scale from "less open" to "more open" that is related to education would give a similar table, however you cut it.
#
# ### 6d. Name the segments and say what they are
#
# Readers remember a name longer than a table. Write:
#
# 1. one short description for each segment, based on the profile in 6b;
# 2. one or two sentences on the whole division: what supports it, and what does it not show?

# %% [markdown] task-6 student
# *Segment 1:*
#
# *Segment 2:*
#
# *Segment 3:*
#
# *(and so on)*
#
# *The whole division:*

# %% [markdown] task-6 solution
# **Example.**
#
# - Segment 1 (17% of the population): would allow few or no immigrants, sees clear costs for the country.
# - Segment 2 (33%): would allow some or few immigrants, sees neither clear costs nor clear benefits.
# - Segment 3 (35%): would allow some immigrants, sees moderate benefits.
# - Segment 4 (15%): would allow many immigrants, sees clear benefits.
#
# The division returns with other seeds and in random halves of the sample, and the more open segments have more people with higher education. The segments are not separate groups: the silhouette is low (0.25), and they are steps on one scale from less to more open.

# %% [markdown] task-6
# Python cannot judge your descriptions. Check them yourself:
#
# - [ ] Does each description say what people **answered**, and not why, or what kind of people they are?
# - [ ] Did you read the first three questions in the right direction (1 = allow many)?
# - [ ] Do you give the share of the **population**, not of the respondents?
# - [ ] Do you say how stable the segments are, and that they have common borders?

# %% [markdown] task-7
# ## Task 7. Save the profiles for Lesson 3.5
#
# In Lesson 3.5 a language model answers a survey as a typical member of one segment. It will receive only a description of the segment, never the answers of individual people. This is why you save two separate files:
#
# | File | What it holds | Where it may go |
# |---|---|---|
# | `segments_checkpoint.json` | one row per segment: size, medians, and the most common gender, age group and education | may be used in a prompt |
# | `segments_members.parquet` | which respondent belongs to which segment | stays on your computer or Drive; do not share it |
#
# Nothing to fill in. Note that "most common" does not mean "most": the file also stores the percentage, so that you can see how typical the category is. Answers about trust are left out on purpose, because in Lesson 3.5 the model is asked about trust and must not see the real answers.

# %% task-7
checkpoint = profile.reset_index()
checkpoint.insert(0, 'country', COUNTRY)
checkpoint.insert(2, 'n', size['respondents'].to_numpy())
checkpoint.insert(3, 'weighted_share', (size['% of the population'] / 100).round(4).to_numpy())
for variable in ('gender', 'agegroup', 'edu3'):
    table = distribution(variable)
    checkpoint[f'typical_{variable}'] = table.idxmax(axis=1).astype(str).to_numpy()
    checkpoint[f'typical_{variable}_percent'] = table.max(axis=1).round(1).to_numpy()

checkpoint.to_json(CLEAN / 'segments_checkpoint.json', orient='records', indent=2, force_ascii=False)
s[['cntry', 'idno', 'segment']].to_parquet(CLEAN / 'segments_members.parquet')
checkpoint.set_index('segment').T

# %% [markdown] task-7
# The last cell of this task opens the first file again and checks it: one row per segment, shares that add up to 1, medians inside the scales, and no information about individual people.

# %% task-7 check
import json

saved = pd.DataFrame(json.loads((CLEAN / 'segments_checkpoint.json').read_text(encoding='utf-8')))
again = 'Run the cells again from Task 6a.'
assert len(saved) == K_FINAL and saved['segment'].tolist() == list(range(1, K_FINAL + 1)), f'The file should have one row per segment. {again}'
assert abs(saved['weighted_share'].sum() - 1) < 0.01, f'The shares of the segments do not add up to 1. {again}'
assert saved[ADMIT].isin([1, 2, 3, 4]).all().all() and saved[IMPACT].isin(range(11)).all().all(), f'A median lies outside its scale. {again}'
assert 'idno' not in saved, f'The file must not contain respondent numbers. {again}'
assert saved['n'].min() >= 10, 'A segment has fewer than 10 respondents. Choose a smaller number of segments in Task 5b.'
print('Task 7: the file is correct. Segments:', len(saved), ' respondents:', saved['n'].sum())

# %% [markdown] optional
# ## Optional: K-Modes for the three questions with four answers
#
# This part is not assessed. Nothing to fill in.
#
# K-Means treats the step from "many" to "some" as equal to the step from "a few" to "none". **K-Modes** (Video 2.3.2) does not: it only counts on how many questions two people gave different answers. It takes the original answers, so there is nothing to reverse or standardise.
#
# The cell uses only the three questions about how many people to allow. It runs the method with five seeds and compares the results, as in Task 4. In Google Colab it first installs the library `kmodes`.

# %% optional
try:
    from kmodes.kmodes import KModes
except ImportError:
    # %pip install -q kmodes==0.12.2
    from kmodes.kmodes import KModes

runs = [KModes(n_clusters=K_FINAL, init='Huang', n_init=5, random_state=seed).fit(s[ADMIT], sample_weight=w) for seed in range(5)]
best = min(runs, key=lambda run: run.cost_)
modes = pd.DataFrame(best.cluster_centroids_, columns=ADMIT).astype(int)
modes['% of the population'] = (100 * pd.Series(w).groupby(best.labels_).sum() / w.sum()).round(1)
ari = [adjusted_rand_score(a.labels_, b.labels_) for a, b in itertools.combinations(runs, 2)]
print(modes.sort_values(ADMIT, ascending=False).to_string(index=False))
print(f'Agreement between seeds (ARI): lowest {min(ari):.2f}, highest {max(ari):.2f}')
print(f"Agreement with your K-Means segments (ARI): {adjusted_rand_score(best.labels_, s['segment']):.2f}")

# %% [markdown] optional
# **How to read it.** Each row shows the most common answers in one group. If the lowest agreement between seeds is far below 0.8, the groups depend on the starting point. Counting differences is a coarse measure when there are only three questions: two people can differ on 0, 1, 2 or 3 of them, and many people are equally far from two groups.
#
# A low agreement with K-Means is no surprise: this division uses three questions instead of six, and another idea of distance. It is a reminder that the method is one of the decisions behind a typology.

# %% [markdown] completion
# ## Completion check
#
# Run the next cell. Then restart the runtime, run all cells from the top, and confirm that the notebook reaches the end without an error (in Colab: *Runtime*, then *Restart session and run all*).

# %% completion
assert {'seeds: lowest ARI', 'halves: lowest ARI'} <= set(stability), 'A stability test is missing. Run the cells of Tasks 4 and 5.'
assert s['segment'].nunique() == len(saved) == K_FINAL, 'The segments and the saved file differ. Run the cells again from Task 6a.'
assert (CLEAN / 'segments_members.parquet').exists(), 'The file with the members is not saved. Run the cells of Task 7.'
print('Lab M2L3 is complete.')

# %% [markdown] completion
# **What to take from this lab.** A clustering method always returns groups. Before you describe them, check that they return with other seeds and in random halves, and compare them on variables you did not use. Report how large they are in the population, and how much they overlap.
#
# **To repeat the lab for another country**, change `COUNTRY` in Task 1a and run all cells below it. The comparisons with the videos and the answer key hold for Austria only. For another country a different number of segments may be the most stable, and the files for Lesson 3.5 will describe that country.
#
# **Limits**
#
# - **Equal steps.** K-Means treats the four answers from "allow many" to "allow none" as equally far apart.
# - **People with all six answers.** Respondents who skipped a question are left out. They may have other attitudes than the rest.
# - **One country, one round.** The same segments need not appear elsewhere or at another time.
# - **A description, not a discovery.** The segments divide a gradual scale into parts that are convenient to describe. They are not groups to which people feel they belong.
