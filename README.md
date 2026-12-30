# AI-Based Student Attendance Risk Prediction System

**DBMS Lab (PCCCS591) Project**
**Author: Shraddha Pandey**

Predicts, at mid-term, which students are likely to finish a course **below 75% attendance**, so the
department can act early. Oracle SQL/PL-SQL stores the data and builds the reports; a logistic
regression model (Python) supplies the prediction.

## How it works (viva summary)

1. **Attendance is stored** in Oracle (`STUDENT`, `COURSE`, `ATTENDANCE`).
2. **SQL views compute features** at the mid-term point (class 24 of 40):
   attendance % so far, attendance % in the last 8 classes (trend), and the same trend
   averaged over all of the student's courses.
3. **Training data comes from completed terms.** For past students the full term is recorded, so the view
   `v_final_result` gives the real outcome (final % below 75 = at risk). The model learns
   "mid-term pattern -> end-of-term result".
4. **Prediction is for the ongoing term**, where only the first 24 classes exist.
   The model gives each student-course pair a risk probability.
5. **PL/SQL builds the report.** Procedure `generate_risk_report` reads the probabilities, assigns
   HIGH / MEDIUM / LOW (>= 0.7 / >= 0.4 / below), and saves the result in `RISK_REPORT` with a `MERGE`.
6. **Early warning.** `v_at_risk_students` marks students who are still at or above 75% today but are predicted
   to fall below it.

The features use only classes up to mid-term, and the label comes from the end of the term, so the model
predicts the future instead of repeating what it already sees.

## Tables

| Table | Purpose |
|---|---|
| `STUDENT` | student details |
| `COURSE` | course, classes per term, mid-term class number |
| `ATTENDANCE` | one row per student, course and class (P / A) |
| `ML_PREDICTION` | probabilities loaded from the Python model |
| `RISK_REPORT` | final report: attendance %, probability, risk level |

## PL/SQL and SQL objects

| Object | Type | What it does |
|---|---|---|
| `get_attendance_pct` | function | attendance % for a student in a course |
| `trg_attendance_date` | trigger | rejects attendance marked for a future date |
| `generate_risk_report` | procedure | explicit cursor, `MERGE`, `COMMIT`, exception handling |
| `v_student_features` | view | mid-term features (uses an analytic `AVG ... OVER`) |
| `v_final_result` | view | end-of-term attendance of completed terms |
| `v_ml_dataset` | view | features + label, exported to Python |
| `v_at_risk_students` | view | HIGH / MEDIUM risk list with alert type |

## How to run

Run in SQL*Plus or SQL Developer as the same Oracle user:

```
@01_schema.sql                -- tables
@02_sample_data.sql           -- 130 students, 14,160 attendance rows
@03_plsql.sql                 -- function, trigger, views, procedure
@04_export_features.sql       -- writes features.csv
```

Then in a terminal (needs `pandas` and `scikit-learn`):

```
python predict_risk.py        -- prints accuracy, writes 05_load_predictions.sql
```

Back in SQL*Plus:

```
@05_load_predictions.sql      -- loads probabilities and runs generate_risk_report
@06_demo_queries.sql          -- results to show
```

`generate_data.py` re-creates `02_sample_data.sql` (fixed random seed, so the data is always the same).

## Results on the sample data

10-fold cross-validated on the 300 completed student-course pairs: **about 88% accuracy** for the model,
against about 85% for the simple rule "attendance already below 75% at mid-term". The model's advantage is that
it also catches students who are still above 75% but are slipping: for the 90 ongoing student-course pairs it
flags 50 as HIGH or MEDIUM risk, and 11 of those are early warnings (still at or above 75% today).

## Project report and viva guide

`reports/` holds the full project report and the viva question guide as PDFs.
`python build.py` inside that folder rebuilds both from the project files and the sample data.

## Live demo website

https://attendance-risk-prediction.vercel.app

The site runs entirely in the browser: the same tables and views on SQLite, the fitted model, and a SQL console.
Oracle itself cannot run on a web host, so the PL/SQL function, trigger and procedure are shown as source only.
`build_site.py` rebuilds the site folder (`attendance-risk-prediction/`) from the Oracle scripts, and the
folder is deployed with `npx vercel deploy --prod`.
