"""Lab M1L1: source of the student and solution notebooks (see scripts/build_notebooks.py)."""
# %% [markdown] title
# # Lab M1L1 — Your Course Environment
#
# **Research problem.** Before you analyse survey data, you need a working environment in which an analysis can be repeated. In this lab you build that environment. Then you prove, on a small file, that a notebook can rebuild its own results from nothing.
#
# **Estimated time:** 40 minutes. **Runtime:** CPU. **Environments:** Google Colab, Binder, local installation.
#
# **Data.** A small invented file supplied with the course. You do not need ESS data or an ESS account yet; that comes in Lab M1L2.

# %% [markdown] before-you-start
# ## Before you start
#
# This may be the first notebook you have ever opened. A notebook consists of **cells**. Text cells, such as this one, explain. Code cells, with a grey background, contain Python instructions. The result of a code cell appears directly below it.
#
# **In Google Colab**
#
# 1. Save your own copy first: *File*, then *Save a copy in Drive*. The notebook opened from the course page cannot store your changes. Continue in the copy, which opens in a new tab.
# 2. When you run the first cell, Colab may warn you that the notebook was not authored by Google. This is expected: it comes from the course repository. Choose *Run anyway*.
# 3. The setup cell asks for permission to use your Google Drive. The course stores your data and results there. If you refuse, the cell stops with an error; run it again and accept.
#
# **In Binder.** You need no account, but the session is temporary. Before you close the tab, download the notebook (*File*, then *Download*).
#
# **In a local installation.** Start JupyterLab from the environment you created on the Setup page.

# %% include how-to-work

# %% [markdown] solution
# *This is the solution version. Use it after you have tried the tasks yourself.*

# %% [markdown] task-1
# ## Task 1. Run the setup cell
#
# Every lab of this course begins with the same cells. Run the next two, one after the other.
#
# The first is short. It stores the address of the course repository and prints nothing.
#
# The second is the **setup cell**. It does three things:
#
# 1. It finds out where the notebook is running: in Colab, or in Binder or a local installation.
# 2. In Colab it connects your Google Drive and installs three packages. This can take a minute.
# 3. It creates the project folders. If they already exist, it leaves them and their contents alone, so you can run the cell as often as you like.
#
# There is nothing to change here. The first lines of the setup cell mention ESS data; they matter from Lab M1L2 on.

# %% course-config

# %% include setup

# %% [markdown] task-1
# The last line of the output shows the path of your project folder. The next cell checks that it contains the four folders of the course:
#
# | Folder | What it holds |
# |---|---|
# | `data/raw` | files exactly as you downloaded them; never changed |
# | `data/clean` | files that your code makes from the raw ones |
# | `notebooks` | your notebooks |
# | `outputs` | tables and charts |
#
# From now on the notebook refers to three of them by short names: `RAW`, `CLEAN` and `OUT`.

# %% task-1 check
for folder in (RAW, CLEAN, PROJECT / 'notebooks', OUT):
    assert folder.is_dir(), f'The folder {folder} does not exist. Run the setup cell again, and then run this one.'
    print('Found:', folder)
print('Task 1: the project folders are ready.')

# %% [markdown] gap-check student
# One more preparation. The next cell switches on a reminder about gaps that you have not filled in. Run it; you do not need to read it.

# %% include gap-check

# %% [markdown] task-2
# ## Task 2. Record the versions
#
# Python is extended by **libraries**: ready-made collections of tools. `pandas`, for example, works with tables. Libraries change over time, and the same instruction may give a different result a year later. That is why every notebook records which versions it used.
#
# Run the cell and compare the numbers with the *Library Versions* annex on the course website.

# %% include versions

# %% [markdown] task-2
# Three differences are normal and need no action:
#
# - `samplics` reports 0.6.0, although the annex gives 0.6.1. The library reports its own version incorrectly.
# - A message may say that `samplics` is no longer developed and recommend another package. The course deliberately keeps this version.
# - In Colab some numbers may be newer than in the annex, because Google updates its libraries.
#
# The list becomes useful when a notebook stops working or when your result differs from someone else's: it is the first thing to compare.

# %% [markdown] task-3
# ## Task 3. Load a data file and look at it
#
# The file `demo_survey.csv` contains 200 **invented** respondents. It has four columns:
#
# | Column | Meaning |
# |---|---|
# | `respondent` | number of the respondent |
# | `region` | region: East, North, South or West |
# | `age` | age in years |
# | `trust_score` | trust, from 0 (none) to 10 (complete) |
#
# The next cell puts a copy of the file into your `data/raw` folder. The line that begins with `if not` means: only if the file is not there yet. This is the rule for raw data in practice: a file in `data/raw` is never overwritten.

# %% task-3
import shutil
from urllib.request import urlretrieve

DEMO_FILE = RAW / 'demo_survey.csv'
course_copy = Path('../../data/demo/demo_survey.csv')      # exists in Binder and in a local installation

if not DEMO_FILE.exists():
    if course_copy.exists():
        shutil.copy(course_copy, DEMO_FILE)
    else:                                                  # Google Colab: download from the course repository
        urlretrieve(f'https://raw.githubusercontent.com/{COURSE_OWNER}/{COURSE_REPO}/{COURSE_RELEASE}'
                    '/data/demo/demo_survey.csv', DEMO_FILE)
print('Data file:', DEMO_FILE)

# %% [markdown] task-3
# Now read the file. What the cell does, line by line:
#
# 1. `import pandas as pd` makes the library `pandas` available under the short name `pd`.
# 2. `pd.read_csv(...)` reads the file. The result is a **DataFrame**: a table with one row per respondent and one column per variable. The sign `=` stores it under the name `demo`.
# 3. `demo.shape` gives the number of rows and columns.
# 4. `demo.dtypes` gives the type of each column.
# 5. `demo.head()` shows the first five rows. The last line of a cell is displayed without `print`.

# %% task-3
import pandas as pd

demo = pd.read_csv(DEMO_FILE)
print('Rows and columns:', demo.shape)
print(demo.dtypes)
demo.head()

# %% [markdown] task-3
# How to read the types: `int64` means whole numbers, `float64` numbers with a decimal part, and `object` text (newer versions of `pandas` write `str`). The numbers 0 to 4 on the left of the table are row labels added by `pandas`, which counts from 0. They are not in the file.
#
# In Colab, buttons such as *Generate code with demo* or *New interactive sheet* may appear below a table, in the language of your Google account. They are suggestions added by Google, not part of the lab. You can ignore them.
#
# Looking at the size, the types and a few rows is the first step with every new file. It shows at once whether something was read incorrectly, for example a number read as text.

# %% task-3 check
assert demo.shape == (200, 4), (
    f'The table should have 200 rows and 4 columns; yours has {demo.shape}. The file in data/raw may be damaged. '
    'Delete demo_survey.csv from that folder and run Task 3 again.')
assert list(demo.columns) == ['respondent', 'region', 'age', 'trust_score'], (
    'The column names are different from those in the table above. Run Task 3 again from its first cell.')
print('Task 3: the file was read correctly.')

# %% [markdown] task-4
# ## Task 4. Compare groups in a table and a chart
#
# **Question:** does average trust differ between regions?
#
# To answer it, you compute the mean of one variable separately for each group formed by another. The file has four columns to choose from: `respondent`, `region`, `age` and `trust_score`. Decide which one plays which role:
#
# - `GROUP`: the column that divides respondents into groups;
# - `OUTCOME`: the column whose mean you want to compare.
#
# Write the two column names between the quotation marks. Write names, not types such as `int64`.
#
# **Example with other data.** For the question "Does average age differ between countries?" you would write `GROUP = 'country'` and `OUTCOME = 'age'`.
#
# Run the cell with the gaps first, and then the check cell below it. If you change a name later, run both again in the same order: Python remembers the old name until you run the cell.
#
# <details><summary><b>Hint</b></summary>
#
# Read the question again. "Average ..." names the outcome; "between ..." names the groups. Spell the names exactly as in the list above, with small letters.
#
# </details>

# %% task-4
GROUP = 'region'          #? GROUP = '___'      # FILL IN: the column that forms the groups
OUTCOME = 'trust_score'   #? OUTCOME = '___'    # FILL IN: the column to average

# %% task-4 check
what_to_do = 'Correct it in the cell above, RUN THAT CELL, and only then run this one.'
for name, column in {'GROUP': GROUP, 'OUTCOME': OUTCOME}.items():
    assert column not in ('int64', 'float64', 'object', 'str'), (
        f'{name} is "{column}". That is a type of data, not the name of a column. '
        f'Choose one of: {", ".join(demo.columns)}. {what_to_do}')
    assert column in demo.columns, (
        f'{name} is "{column}", but the file has no such column. Choose one of: {", ".join(demo.columns)}. {what_to_do}')
assert GROUP == 'region', f'GROUP is "{GROUP}", which does not divide respondents into regions. {what_to_do}'
assert OUTCOME == 'trust_score', f'OUTCOME is "{OUTCOME}", but the question is about average trust. {what_to_do}'
print('Task 4: the roles of the two columns are correct.')

# %% [markdown] task-4
# Now the table. `groupby` divides the respondents into groups, `[OUTCOME]` selects one column, and `agg` computes the statistics you name: the mean and the number of respondents (`count`). `round(2)` keeps two decimal places.

# %% task-4
means = demo.groupby(GROUP)[OUTCOME].agg(['mean', 'count']).round(2)
means

# %% [markdown] task-4
# Each row is one region. Write down the four means, or leave this output visible: at the end of the lab you will check that the notebook produces the same numbers again.
#
# Next, the same means as a bar chart. Fill in two texts:
#
# - `TITLE`: what the chart shows, so that a reader understands it without the rest of the notebook;
# - `Y_LABEL`: what the height of the bars means, with the range of the scale.
#
# Any clear wording is correct.
#
# <details><summary><b>Hint</b></summary>
#
# A useful title names the statistic, the variable and the groups, for example "Mean age by country" for a different chart. A useful axis label gives the unit or the scale, for example "Mean age (years)".
#
# </details>
#
# The remaining lines are ready. `sns.barplot` draws one bar per group. `errorbar=None` switches off the marks of uncertainty, which you will learn to compute correctly later in this module. `set_ylim(0, 10)` shows the whole scale, so that small differences do not look large. `savefig` saves the chart in your `outputs` folder.

# %% task-4
import matplotlib.pyplot as plt
import seaborn as sns

TITLE = 'Mean trust score by region (invented data)'   #? TITLE = '___'      # FILL IN: what the chart shows
Y_LABEL = 'Mean trust score (0 to 10)'                 #? Y_LABEL = '___'    # FILL IN: what the bars measure

ax = sns.barplot(data=demo, x=GROUP, y=OUTCOME, order=sorted(demo[GROUP].unique()),
                 errorbar=None, color='#4477AA')
ax.set(title=TITLE, xlabel='Region', ylabel=Y_LABEL)
ax.set_ylim(0, 10)
plt.savefig(OUT / 'm1l1_first_chart.png', dpi=150, bbox_inches='tight')
plt.show()

# %% task-4 check
assert TITLE.strip() and Y_LABEL.strip(), (
    'The title or the axis label is empty. Write both in the cell above, run it again, and then run this one.')
assert (OUT / 'm1l1_first_chart.png').exists(), 'The chart was not saved. Run the cell above again.'
print('Task 4: the chart is saved in', OUT)

# %% [markdown] task-5
# ## Task 5. Write down what the chart shows, and what it does not
#
# A chart without a comment invites the reader to see more in it than there is. In a notebook the comment stands next to the result, in a text cell. Text cells use **Markdown**, a simple way of formatting: `**word**` gives bold type, and a line that begins with `## ` is a heading.
#
# Edit the next cell: double-click it, replace the dots, and press Shift+Enter. Write:
#
# 1. one sentence on what the chart compares and what you see;
# 2. one reason not to draw conclusions from it.
#
# <details><summary><b>Hint</b></summary>
#
# For the second sentence ask: where do these data come from? How many respondents are there in each region (see the table)? Does the chart show how uncertain the means are?
#
# </details>

# %% [markdown] task-5 student
# **What the chart shows.** ...
#
# **Limitation.** ...

# %% [markdown] task-5 solution
# **What the chart shows.** The chart compares the mean trust score in four regions. The means lie between 4.87 (East) and 5.59 (North), so they differ by less than one point on a scale from 0 to 10.
#
# **Limitation.** The data are invented, so the chart says nothing about any real population.
#
# *Other correct limitations:* there are only 42 to 65 respondents in each region, so differences of this size can arise by chance; the chart does not show how uncertain the means are; the means are unweighted. Weights are introduced in Lesson 1.2 and uncertainty in Lesson 1.6.

# %% [markdown] task-6
# ## Task 6. When the screen and the memory disagree
#
# Python remembers what you have **run**, not what you see on the screen. This short experiment shows why that matters. There is nothing to fill in, but follow the steps in order.
#
# **Step 1.** Run the next two cells. The first sets a minimum age. The second counts the respondents who are at least that old.

# %% task-6
MIN_AGE = 30

# %% task-6
print('Respondents included:', (demo['age'] >= MIN_AGE).sum())

# %% [markdown] task-6
# **Step 2.** In the first of these two cells change `30` to `60`, but **do not run it**.
#
# **Step 3.** Before you go on, predict: what will the second cell print if you run it now? Then run **only the second cell**.
#
# **Step 4.** Now run the first cell, and then the second again. What has changed?
#
# **Step 5.** Change the value back to `30` and run both cells.

# %% [markdown] task-6 student
# *Your answer:* In Step 3 the number of respondents was ..., because ...

# %% [markdown] task-6 solution
# **Answer.** In Step 3 the number stays the same, 157, because the edited cell has not been run: in memory `MIN_AGE` is still 30, although the screen shows 60. Only in Step 4 does it change, to 73. A reader of the notebook in Step 3 would see the condition "at least 60" next to a result computed for "at least 30".

# %% [markdown] task-6
# In a real analysis nobody would notice such an error by looking at the notebook. One test finds it: empty the memory and run everything from the top. That is the last task.

# %% [markdown] task-7
# ## Task 7. Restart and run all
#
# 1. In Colab choose *Runtime*, then *Restart session and run all*. In Binder or JupyterLab choose *Kernel*, then *Restart Kernel and Run All Cells*. Confirm if you are asked. In Colab you may have to allow access to Drive again.
# 2. Wait until all cells have run. The numbers in square brackets next to the cells should now go up from 1 without jumps.
# 3. Compare the four means in Task 4 with those you had before. They should be identical.
#
# The last cell confirms that the notebook has reached its end. If the run stops earlier, the cell with the error message is the place to start: it usually needs something that an earlier cell no longer provides.

# %% completion
expected = {'East': 4.87, 'North': 5.59, 'South': 5.13, 'West': 5.53}
assert means['mean'].to_dict() == expected, (
    'The means differ from the expected ones. Check that you have not changed the file or the cells of Tasks 3 and 4.')
assert MIN_AGE == 30, 'Task 6, Step 5: change MIN_AGE back to 30, and then restart and run all cells again.'
assert (OUT / 'm1l1_first_chart.png').exists(), 'The chart is missing. Run Task 4 again.'
print('Lab M1L1 is complete.')

# %% [markdown] completion
# If you see "Lab M1L1 is complete." after a restart, your environment works, and you have a notebook that rebuilds its own results. Every lab in this course ends with the same test.
#
# **Keep your work.** In Colab your copy is saved in Drive. In Binder download the notebook now, before you close the tab.
