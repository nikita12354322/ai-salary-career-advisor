# Project instructions for Codex

Project name:
AI Salary & Career Advisor

Goal:
Build a simple competition-ready machine learning project that predicts salary expectations for IT/Data Science candidates using HeadHunter resume data.

User level:
The author is a beginner. Keep the project understandable and easy to defend.

Main rules:
- Do not invent metrics.
- All metrics must be calculated by running code on real data.
- Do not claim that the model guarantees salary growth.
- Use careful wording: "the model estimates", "the data shows association", "the recommendation may help".
- Prefer simple reliable code over complex architecture.
- The project must be easy to run locally.

Main dataset:
data/raw/dst-3.0_16_1_hh_database.csv

Currency dataset:
data/raw/ExchangeRates.csv

Additional dataset:
data/raw/ds_salaries.csv

Legacy notebooks:
notebooks/legacy/project1.ipynb
notebooks/legacy/project2.ipynb
notebooks/legacy/project3.ipynb

Expected final structure:
src/
app/
models/
reports/
data/
notebooks/
README.md
requirements.txt
presentation_plan.md
defense_questions.md

Main pipeline:
1. Data review
2. Data preprocessing
3. Feature engineering
4. Model training
5. Model evaluation
6. Feature importance
7. Streamlit app
8. README
9. Defense materials