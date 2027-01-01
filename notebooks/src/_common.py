"""Cells shared by all lab notebooks; used through `# %% include <name>`.

Library versions in the install line must equal requirements.txt (checked in tests/test_notebooks.py).
"""
# %% setup
# To try this notebook without ESS data, remove the first # in the next line.
# DATA_SOURCE = 'synthetic'

# 1. Detect the environment and choose where project files are stored
import sys
from pathlib import Path

if 'google.colab' in sys.modules:                  # Google Colab
    from google.colab import drive
    drive.mount('/content/drive')                  # persistent storage on your Drive
    PROJECT = Path('/content/drive/MyDrive/ess-course')
    # %pip install -q pyreadstat==1.3.8 samplics==0.6.1 missingno==0.5.2
else:                                              # Binder or local installation
    PROJECT = Path.home() / 'ess-course'           # packages come from requirements.txt
if DATA_SOURCE == 'synthetic':                     # keep test files apart from your own
    PROJECT = PROJECT.with_name('ess-course-synthetic')

# 2. Define project paths in one place
RAW, CLEAN, OUT = PROJECT/'data'/'raw', PROJECT/'data'/'clean', PROJECT/'outputs'
for folder in (RAW, CLEAN, OUT, PROJECT/'notebooks'):
    folder.mkdir(parents=True, exist_ok=True)
print('Project folder:', PROJECT)

# %% versions
import sys, pandas, numpy, statsmodels, pyreadstat, samplics
print('Python', sys.version.split()[0])
for lib in (pandas, numpy, statsmodels, pyreadstat, samplics):
    print(lib.__name__, lib.__version__)

# %% gap-check student
# Nothing to fill in or to study here. This cell switches on a reminder:
# if you run a cell that still has an empty gap, a message tells you so.
import ast
from IPython import get_ipython
from IPython.core.error import InputRejected

GAP = '_' * 3

class EmptyGap(InputRejected):
    def _render_traceback_(self):                  # show the message only, without technical details
        return [f'EmptyGap: {self}']

class GapCheck(ast.NodeTransformer):
    def visit(self, node):
        if GAP in (getattr(node, 'id', None), getattr(node, 'value', None)):
            raise EmptyGap(f'line {node.lineno} of this cell still has an empty gap. The cell was not run. '
                           f'Replace every {GAP} with your answer, then run the cell again.')
        return super().visit(node)

checks = get_ipython().ast_transformers
checks[:] = [c for c in checks if type(c).__name__ != 'GapCheck'] + [GapCheck()]
print('Reminder about empty gaps: on')

# %% data
ESS_FILE = RAW / 'ess_integrated.sav'       # the only place the file name appears

if DATA_SOURCE == 'synthetic':
    try:
        import course_tools
    except ImportError:                     # Google Colab: install the course helpers
        # %pip install -q --no-deps "git+https://github.com/{COURSE_OWNER}/{COURSE_REPO}@{COURSE_RELEASE}"
        pass
    from course_tools import write_synthetic_sav
    write_synthetic_sav(ESS_FILE, COURSE_OWNER, COURSE_REPO, COURSE_RELEASE)
    print('You are running this notebook on synthetic data. The file has the structure of ESS data '
          'but random content. The code runs; the results have no substantive meaning.')
elif not ESS_FILE.exists():
    raise FileNotFoundError(f'Save the ESS file as {ESS_FILE}. Files there now: '
                            f'{sorted(p.name for p in RAW.iterdir())}')
print('Data file:', ESS_FILE.name)

# %% [markdown] how-to-work
# **How to work.** Run the cells from top to bottom. Some cells contain a gap, written `___` and marked `# FILL IN`. Replace `___` with your own code before you run the cell; a cell with an empty gap does not run, and a message tells you which line to fill in. After most tasks a check cell tells you whether you can go on; do not edit check cells (they contain `assert`). The answer key is on the lesson page.
#
# **New to Python?** To run a cell, click it and press Shift+Enter. Text after `#` is a comment for the reader; Python ignores it. If a cell stops with an error, read the last line of the message first: it usually says what is wrong. Correct the cell, run it again, and continue from there. Where you see **Hint**, click it for help with the gap.

# %% data-step1
import pandas as pd

STEP1 = CLEAN / 'ess_clean_step1.parquet'   # written by Lab M1L2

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
elif not STEP1.exists():
    raise FileNotFoundError(f'{STEP1} does not exist. Run Lab M1L2 to the end first: it creates this file. '
                            'If you skipped that lab, run the catch-up notebook (page "Setup: ESS data" of the course website). '
                            'In Binder, do this in the same session, or upload the file you saved earlier.')
clean = pd.read_parquet(STEP1)
print('Respondents and columns:', clean.shape)

# %% data-clean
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
                            'If you skipped that lab, run the catch-up notebook (page "Setup: ESS data" of the course website). '
                            'In Binder, do this in the same session, or upload the file you saved earlier.')
clean = pd.read_parquet(DATA_FILE)
print('Data file:', DATA_FILE.name)
print('Respondents and columns:', clean.shape)
