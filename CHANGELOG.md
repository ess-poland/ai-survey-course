# Changelog

Versions before v1.0 are working versions. The first DOI is issued with v1.0.

## Unreleased

- Lessons 1.1 and 1.2: five practice questions each. The section "Practice" on lesson pages is now called "Check your knowledge".
- Synthetic data file `ess_synthetic.csv` added to the repository; it had been left out by an ignore rule.
- Library versions matched to Google Colab; Library Versions annex written; tests run with Python 3.12 and 3.13.
- Lab M1L1: student and solution notebooks; lesson page, answer key and the setup cell in Reading R1.1 matched to them.
- Lab M1L2: first course notebook (student and solution versions), built from `notebooks/src/M1L2.py`.
- Lab M1L3: student and solution notebooks; lesson page and answer key matched to them; the example in Reading R1.3 now shows the age pattern found in ESS data. Household income added to the synthetic data.
- Lab M1L4: student and solution notebooks; lesson page and answer key matched to them.
- Catch-up notebook for Modules 1 and 2: rebuilds the files of Labs M1L2 and M1L4 from the participant's ESS download. Labs M1L3 to M1L6 mention it when a file is missing.
- `course_tools.recode_missing` now works as in Lab M1L2.
- Lab M1L6: student and solution notebooks; lesson page and answer key matched to them; synthetic data extended with six variables.
- Data Annex: `Ttest` treats the two groups as independent samples.
- Lab M1L5: student and solution notebooks; lesson page and answer key matched to them; table of trust in politicians by country and round for participants without a multi-round file.
- Labs M1L2 and M1L4: a cell with an empty gap no longer runs; a message names the line to fill in.
- Lab M2L1: student and solution notebooks; lesson page, answer key and Data Annex matched to them; the lab needs no separate download for all countries. Five practice questions for Lesson 2.1.
- Lab M2L3: student and solution notebooks; lesson page, answer key and Data Annex matched to them; the file of segment profiles for Lesson 3.5 no longer contains trust, and segment membership is a separate file. Synthetic data extended with four variables. Five practice questions for Lesson 2.3.
- Lab M2L4: student and solution notebooks; lesson page, answer key and Data Annex matched to them; the lab uses Italy, gives the functions of the pipeline ready-made, and uses `scikit-learn` where `miceforest` does not work. Five practice questions for Lesson 2.4.
- Second catch-up notebook: rebuilds the segment files of Lab M2L3 for Lesson 3.5. The page "ESS data" says which notebook you need.
- Data Annex: how to get the file with several rounds, and the countries with self-completion in Round 10.
- Data Annex: ESS round, edition, file name, the variables of Labs M1L2 and M1L4, and the published reference value for Lab M1L4.
- Binder buttons use mybinder.org; the GESIS Notebooks address no longer resolves.
- The download button saves the notebook file instead of showing its content; Colab and Binder open in a new tab.

## 0.1.0 · 2026-12-30 (working)

State of the course at the end of the project co-financed under agreement 2023/WK/03. In preparation: lab notebooks, practice questions for 14 lessons, most annexes. ESS Round 12 is not covered: the round was not completed within the project period, for reasons beyond the team's control. The course will be developed further in the next edition of the project.

- GitHub organisation renamed from `european-social-survey` to `ess-poland`; the website address changes accordingly.
- All 61 lesson videos on the lesson pages: HTML5 player with captions, poster image and transcript; MP4 files in the releases `media-m1`, `media-m2`, `media-m3`.
- Course authorship: Polish ESS Team. Funding notice (agreement 2023/WK/03) and the logos of the Polish ESS and of the Minister of Science and Higher Education in the footer of every page.
- Quarto website skeleton with `dev` and `ess` profiles; shortcodes `notebook`, `lecture`, `practice`.
- Lesson pages for all 15 lessons, module pages, two assignments and the capstone, converted from the build files.
- Setup pages (Colab, Binder, local installation, ESS data), Start here, About, annex placeholders.
- Practice questions for Lesson 1.4 (draft).
- Synthetic ESS-structured data and the demonstration file; content checks; CI workflows.
