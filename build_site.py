"""
AI-Based Student Attendance Risk Prediction System - DBMS Lab (PCCCS591)
Author: Shraddha Pandey

Builds the web demo folder (attendance-risk-prediction/):
  * attendance.db  - the same data and views, in SQLite so it can run inside the browser
  * model.json     - the fitted model (from predict_risk.py)
  * sql/           - copies of the Oracle scripts, shown read-only on the site

The views are taken straight from 03_plsql.sql, so the site and the Oracle scripts cannot drift apart.
Usage: python build_site.py      (needs pandas and scikit-learn)
"""
import csv
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import generate_data as g

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "attendance-risk-prediction")
os.makedirs(os.path.join(OUT, "sql"), exist_ok=True)

DDL = """
CREATE TABLE student (student_id INTEGER PRIMARY KEY, student_name TEXT NOT NULL, department TEXT NOT NULL, admission_year INTEGER NOT NULL);
CREATE TABLE course (course_id INTEGER PRIMARY KEY, course_name TEXT NOT NULL, total_classes INTEGER NOT NULL, midterm_class INTEGER NOT NULL);
CREATE TABLE attendance (student_id INTEGER NOT NULL, course_id INTEGER NOT NULL, class_no INTEGER NOT NULL, class_date TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('P','A')), PRIMARY KEY (student_id, course_id, class_no));
CREATE TABLE ml_prediction (student_id INTEGER NOT NULL, course_id INTEGER NOT NULL, risk_prob REAL NOT NULL, PRIMARY KEY (student_id, course_id));
CREATE TABLE risk_report (student_id INTEGER NOT NULL, course_id INTEGER NOT NULL, attendance_pct REAL, risk_prob REAL NOT NULL,
  risk_level TEXT NOT NULL, generated_on TEXT NOT NULL, PRIMARY KEY (student_id, course_id));
"""

students, attendance = g.build()
db_path = os.path.join(OUT, "attendance.db")
if os.path.exists(db_path):
    os.remove(db_path)
db = sqlite3.connect(db_path)
db.executescript(DDL)
db.executemany("INSERT INTO course VALUES (?,?,?,?)", [(c, n, g.TOTAL, g.MID) for c, n in g.COURSES])
db.executemany("INSERT INTO student VALUES (?,?,?,?)", students)
db.executemany("INSERT INTO attendance VALUES (?,?,?,?,?)", [(a, b, c, str(d), e) for a, b, c, d, e in attendance])

# Views come from the Oracle file. SQLite divides integers, so 100 * x becomes 100.0 * x.
plsql = open(os.path.join(HERE, "03_plsql.sql"), encoding="utf-8").read()
for name, body in re.findall(r"CREATE OR REPLACE VIEW (\w+) AS(.*?);", plsql, re.S):
    db.execute(f"CREATE VIEW {name} AS {body.replace('100 *', '100.0 *')}")
db.commit()

# Export the dataset view -> run the real predict_risk.py -> load its predictions
work = tempfile.mkdtemp()
rows = db.execute("SELECT * FROM v_ml_dataset ORDER BY student_id, course_id").fetchall()
with open(os.path.join(work, "features.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["student_id", "course_id", "pct_so_far", "pct_last8", "all_courses_l8", "final_label"])
    w.writerows([["" if v is None else v for v in r] for r in rows])
subprocess.run([sys.executable, os.path.join(HERE, "predict_risk.py")], cwd=work, check=True,
               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
for line in open(os.path.join(work, "05_load_predictions.sql"), encoding="utf-8"):
    if line.startswith("INSERT INTO ml_prediction"):
        db.execute(line.rstrip().rstrip(";"))

# Same thresholds as the Oracle procedure generate_risk_report
db.execute("""
INSERT INTO risk_report
SELECT p.student_id, p.course_id,
       ROUND(100.0 * SUM(CASE WHEN a.status = 'P' THEN 1 ELSE 0 END) / COUNT(*), 2),
       p.risk_prob,
       CASE WHEN p.risk_prob >= 0.7 THEN 'HIGH' WHEN p.risk_prob >= 0.4 THEN 'MEDIUM' ELSE 'LOW' END,
       '2025-09-26'
  FROM ml_prediction p
  JOIN attendance a ON a.student_id = p.student_id AND a.course_id = p.course_id
 GROUP BY p.student_id, p.course_id, p.risk_prob""")
db.commit()

# Must agree with the numbers quoted in README.md
n_train = db.execute("SELECT COUNT(*) FROM v_ml_dataset WHERE final_label IS NOT NULL").fetchone()[0]
flagged = db.execute("SELECT COUNT(*) FROM v_at_risk_students").fetchone()[0]
early = db.execute("SELECT COUNT(*) FROM v_at_risk_students WHERE alert_type = 'EARLY WARNING'").fetchone()[0]
print(f"training rows {n_train}, flagged {flagged}, early warnings {early}")
assert (n_train, flagged, early) == (300, 50, 11), "site data no longer matches README.md"
db.execute("VACUUM")
db.close()

shutil.copy(os.path.join(work, "model.json"), os.path.join(OUT, "model.json"))
for fn in ["01_schema.sql", "03_plsql.sql", "04_export_features.sql",
           "06_demo_queries.sql", "predict_risk.py"]:
    shutil.copy(os.path.join(HERE, fn), os.path.join(OUT, "sql", fn))
shutil.rmtree(work)
print("built", OUT, f"({os.path.getsize(db_path) // 1024} KB database)")
