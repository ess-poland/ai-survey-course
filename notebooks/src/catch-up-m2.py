"""Catch-up notebook for Lesson 3.5: rebuilds the segment files saved in Lab M2L3.

One version only, without gaps. tests/test_notebooks.py checks that the result equals that of the lab.
"""
# %% [markdown] title
# # Catch-up — The Segment Files from Lab M2L3
#
# This notebook rebuilds the two files that Lab M3L5 needs:
#
# | File | What it holds | Where it may go |
# |---|---|---|
# | `segments_checkpoint.json` | one row per segment: size, medians, and the most common gender, age group and education | may be used in a prompt |
# | `segments_members.parquet` | which respondent belongs to which segment | stays on your computer or Drive; do not share it |
#
# **Who needs it?** You skipped Lab M2L3, you start the course in Module 3, or you work in Binder, where files disappear when a session ends. If you did Lab M2L3 and have both files, you do not need this notebook.
#
# **Estimated time:** 10 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Before you start.** You need the file `ess_clean.parquet`. It comes from Lab M1L4, or from the first catch-up notebook ("The Files from Labs M1L2 and M1L4", page "Setup: ESS data" of the course website). If you have neither, run that notebook first. In Binder, run it in the same session.
#
# **How to work.** There is nothing to fill in. Run the cells from top to bottom: click a cell and press Shift+Enter.
#
# The notebook makes the decisions for you: Austria, and four segments. Lesson 2.3 explains why, and Lab M2L3 lets you check whether the segments are stable.

# %% course-config

# %% [markdown]
# ## Setup
#
# The first cell prepares storage and paths. The second records library versions. The third opens your data.

# %% include setup

# %% include versions

# %% include data-clean

# %% [markdown] overwrite
# **Your existing files.** If you did Lab M2L3, you may have chosen another country or another number of segments. This notebook would replace your files. The next cell therefore stops if it finds one of them. If you do want to replace them, change `False` to `True` in the first line and run the cell again.

# %% overwrite
OVERWRITE = False

CHECKPOINT, MEMBERS = CLEAN / 'segments_checkpoint.json', CLEAN / 'segments_members.parquet'
existing = [f.name for f in (CHECKPOINT, MEMBERS) if f.exists()]
if existing and not OVERWRITE:
    raise FileExistsError(f'You already have {existing} in {CLEAN}. To replace, write OVERWRITE = True '
                          'in the first line of this cell and run it again.')
print('Files to be replaced:', existing or 'none')

# %% [markdown] step-1
# ## Step 1. Prepare the six questions
#
# The segments are built from six questions about immigration. Three ask how many people to allow (1 many to 4 none): people of the same ethnic group as the majority, of a different ethnic group, and from poorer countries outside Europe. Three ask about consequences (0 bad to 10 good): for the economy, for cultural life, and for the country as a place to live.
#
# The cell keeps people in Austria who answered all six questions. It turns the first three scales round, so that a higher number always means more open to immigration. Then it standardises the answers, so that each question has a similar influence.

# %% step-1
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

COUNTRY = 'AT'
K = 4                                              # number of segments

ADMIT = ['imsmetn', 'imdfetn', 'impcntr']          # how many people to allow
IMPACT = ['imbgeco', 'imueclt', 'imwbcnt']         # consequences for the country
QUESTIONS = ADMIT + IMPACT

if 'edu3' not in clean:
    levels = {1: 'lower', 2: 'lower', 3: 'medium', 4: 'medium', 5: 'higher', 6: 'higher', 7: 'higher'}
    clean['edu3'] = pd.Categorical(clean['eisced'].map(levels), categories=['lower', 'medium', 'higher'], ordered=True)
if 'agegroup' not in clean:
    clean['agegroup'] = pd.cut(clean['agea'], bins=[14, 29, 49, 69, 120], labels=['15-29', '30-49', '50-69', '70+'])
clean['gender'] = clean['gndr'].map({1: 'man', 2: 'woman'})

s = clean[clean['cntry'] == COUNTRY].dropna(subset=QUESTIONS).copy()
for item in ADMIT:
    s[item + '_r'] = 5 - s[item]
ITEMS = [item + '_r' for item in ADMIT] + IMPACT
X = StandardScaler().fit_transform(s[ITEMS])       # one row per person, one column per question
w = s['anweight'].to_numpy()                       # the analysis weight
print('Respondents with all six answers:', len(s))

# %% [markdown] step-2
# ## Step 2. Find the segments
#
# K-Means puts people with similar answers together. The cell uses the same settings as Lab M2L3, so it gives the same segments. It numbers them from **1, the least open**, to **4, the most open**.

# %% step-2
labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X, sample_weight=w).labels_
openness = pd.Series(X.mean(axis=1)).groupby(labels).mean()          # average openness of each segment
s['segment'] = openness.rank().astype(int).loc[labels].to_numpy()    # 1 = least open
print('Segments:', sorted(s['segment'].unique().tolist()))

# %% [markdown] step-3
# ## Step 3. Describe the segments and save the files
#
# For each segment the cell calculates its share of the population, the weighted median of each question on its original scale, and the most common gender, age group and education with their percentages. "Most common" does not mean "most": look at the percentage.
#
# On the first three questions, 1 means "allow many" and 4 means "allow none".
#
# The description leaves out trust on purpose. In Lesson 3.5 a language model is asked about trust, and it must not see the real answers.

# %% step-3
def weighted_median(values, weights):
    """The smallest answer at which at least half of the weight is reached."""
    d = pd.DataFrame({'v': values, 'w': weights}).dropna().sort_values('v')
    return d['v'][d['w'].cumsum() >= d['w'].sum() / 2].iloc[0]

groups = s.groupby('segment')
profile = pd.DataFrame({q: {number: weighted_median(g[q], g['anweight']) for number, g in groups} for q in QUESTIONS})
profile.index.name = 'segment'

checkpoint = profile.reset_index()
checkpoint.insert(0, 'country', COUNTRY)
checkpoint.insert(2, 'n', groups.size().to_numpy())
checkpoint.insert(3, 'weighted_share', (groups['anweight'].sum() / s['anweight'].sum()).round(4).to_numpy())
for variable in ('gender', 'agegroup', 'edu3'):
    table = 100 * pd.crosstab(s['segment'], s[variable], values=s['anweight'], aggfunc='sum', normalize='index')
    checkpoint[f'typical_{variable}'] = table.idxmax(axis=1).astype(str).to_numpy()
    checkpoint[f'typical_{variable}_percent'] = table.max(axis=1).round(1).to_numpy()

checkpoint.to_json(CHECKPOINT, orient='records', indent=2, force_ascii=False)
s[['cntry', 'idno', 'segment']].to_parquet(MEMBERS)
print('Saved:', CHECKPOINT)
print('Saved:', MEMBERS)
checkpoint.set_index('segment').T

# %% [markdown] check
# ## Check the result
#
# The cell opens both files again. It checks that there is one row per segment, that the shares add up to 1, that the medians lie inside the scales, and that both files describe the same people. Then it compares the shares with those in the answer key of Lab M2L3.

# %% check
import json

saved = pd.DataFrame(json.loads(CHECKPOINT.read_text(encoding='utf-8')))
members = pd.read_parquet(MEMBERS)
again = 'Run all cells again from the top.'
assert saved['segment'].tolist() == list(range(1, K + 1)), f'The file should have one row per segment. {again}'
assert abs(saved['weighted_share'].sum() - 1) < 0.01, f'The shares of the segments do not add up to 1. {again}'
assert saved[ADMIT].isin([1, 2, 3, 4]).all().all() and saved[IMPACT].isin(range(11)).all().all(), f'A median lies outside its scale. {again}'
assert 'idno' not in saved, f'The file with the profiles must not contain respondent numbers. {again}'
assert members['segment'].value_counts().sort_index().tolist() == saved['n'].tolist(), f'The two files do not describe the same people. {again}'

if DATA_SOURCE == 'synthetic':
    print('Comparison with Lab M2L3: skipped. Synthetic data cannot reproduce it.')
else:
    ours, lab = (100 * saved['weighted_share']).round(1).tolist(), [16.7, 33.1, 35.3, 14.9]
    print('Share of the population, %:', ours, ' answer key of Lab M2L3:', lab)
    if max(abs(a - b) for a, b in zip(ours, lab)) > 0.5:
        print('The shares differ. Your files can be used, but your ESS file is probably another edition than the one in the Data Annex.')
print('Catch-up is complete. You can close this notebook and open Lab M3L5.')

# %% [markdown] check
# **What next?** Open Lab M3L5 and run it in the same environment: Colab labs find the files on your Google Drive. In Binder, open the lab in the same session, because the files disappear when it ends.
#
# The segments are a description, not a discovery: they divide a gradual scale from less to more open into four convenient parts. Lesson 2.3 explains what supports this division and what it does not show.
#
# The file `segments_members.parquet` contains respondent numbers. Keep it for yourself: do not publish it, and do not send it to online AI services.
