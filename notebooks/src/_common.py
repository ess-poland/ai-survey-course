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
