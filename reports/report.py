"""Builds the project report HTML. Author: Shraddha Pandey"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import *

sys.path.insert(0, PROJECT)
import generate_data as gd  # noqa: E402

TITLE = "AI-Based Student Attendance Risk Prediction System"
NAME, ROLL, ENROLL = "Shraddha Pandey", "07", "12024052017024"


def read(fn):
    return open(os.path.join(PROJECT, fn), encoding="utf-8").read()


def extract(sql, header, kind):
    i = sql.index(header)
    j = sql.index("\nEND;\n/", i) + 7 if kind == "plsql" else sql.index(";\n", i) + 1
    return sql[i:j].rstrip()


def tbl(head, rows, num=(), widths=None):
    h = "".join(f'<th class="{"n" if i in num else ""}">{esc(x)}</th>' for i, x in enumerate(head))
    if widths:
        h = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>" + f"<thead><tr>{h}</tr></thead>"
    else:
        h = f"<thead><tr>{h}</tr></thead>"
    b = "".join("<tr>" + "".join(f'<td class="{"n" if i in num else ""}">{x}</td>' for i, x in enumerate(r)) + "</tr>" for r in rows)
    return f"<table>{h}<tbody>{b}</tbody></table>"


def code(s, keep=False):
    return f'<pre class="{"keep" if keep else ""}">{esc(s)}</pre>'


# --------------------------------------------------------------------------- real checks (used in Chapter 9)
def run_checks(c):
    db, d = c["db"], c["data"]
    students, att = gd.build()
    a = pd.DataFrame(att, columns=["sid", "cid", "k", "dt", "st"])
    a["p"] = (a.st == "P").astype(int)
    m = a[(a.k <= 24)]
    g = m.groupby(["sid", "cid"])
    so = (100 * g.p.mean()).round(2).rename("so")
    l8 = (100 * m[m.k > 16].groupby(["sid", "cid"]).p.mean()).round(2).rename("l8")
    ex = pd.concat([so, l8], axis=1).reset_index()
    ex["al"] = ex.groupby("sid").l8.transform("mean").round(2)
    j = d.merge(ex, left_on=["student_id", "course_id"], right_on=["sid", "cid"])
    diff = max((j.pct_so_far - j.so).abs().max(), (j.pct_last8 - j.l8).abs().max(), (j.all_courses_l8 - j.al).abs().max())
    r = dict(t1_rows=len(j), t1_diff=float(diff))
    # T2: labelled vs unlabelled
    r["t2_train"] = int(d.final_label.notna().sum())
    r["t2_ongoing"] = int(d.final_label.isna().sum())
    # T3: change every class after 24; the features must not change
    mem = sqlite3.connect(":memory:")
    db.backup(mem)
    before = mem.execute("SELECT * FROM v_student_features ORDER BY 1,2").fetchall()
    mem.execute("UPDATE attendance SET status = CASE status WHEN 'P' THEN 'A' ELSE 'P' END WHERE class_no > 24")
    after = mem.execute("SELECT * FROM v_student_features ORDER BY 1,2").fetchall()
    r["t3_same"] = before == after
    r["t3_n"] = len(before)
    # T4: thresholds
    r["t4_bad"] = db.execute("""SELECT COUNT(*) FROM risk_report WHERE
        (risk_prob >= 0.7 AND risk_level <> 'HIGH') OR (risk_prob >= 0.4 AND risk_prob < 0.7 AND risk_level <> 'MEDIUM')
        OR (risk_prob < 0.4 AND risk_level <> 'LOW')""").fetchone()[0]
    r["t4_n"] = db.execute("SELECT COUNT(*) FROM risk_report").fetchone()[0]
    assert r["t1_diff"] < 0.011 and r["t3_same"] and r["t4_bad"] == 0, r
    return r


# --------------------------------------------------------------------------- report
def build(c, pages=None):
    pages = pages or {}
    m, rep, train, y = c["model"], c["rep"], c["train"], c["y"]
    pred, rule = c["pred"], c["rule"]
    cm, cr = confusion_matrix(y, pred), confusion_matrix(y, rule)
    chk = run_checks(c)
    plsql, schema = read("03_plsql.sql"), read("01_schema.sql")
    lines_svg, _ = fig_lines(c)
    levels_svg, lv = fig_levels(c)
    hist_svg, hist = fig_hist(c)
    L = {r: rep[rep.risk_level == r] for r in ("HIGH", "MEDIUM", "LOW")}
    flagged = rep[rep.risk_level != "LOW"]
    early = flagged[flagged.attendance_pct >= 75].sort_values("risk_prob", ascending=False)
    below = flagged[flagged.attendance_pct < 75]
    stu = pd.read_sql("SELECT * FROM student", c["db"]).set_index("student_id").student_name
    cou = pd.read_sql("SELECT * FROM course", c["db"]).set_index("course_id").course_name
    n_flag_students = flagged.student_id.nunique()
    n_high_students = L["HIGH"].student_id.nunique()
    hidden_mask = ((train.pct_so_far >= 75) & (y == 1)).values
    safe_mask = ((train.pct_so_far >= 75) & (y == 0)).values
    n_hidden, caught = int(hidden_mask.sum()), int(pred[hidden_mask].sum())
    n_safe, false_alarm = int(safe_mask.sum()), int(pred[safe_mask].sum())
    tn, fp, fn, tp = cm.ravel()
    rtn, rfp, rfn, rtp = cr.ravel()
    means = train.groupby("final_label")[FEATURES].mean().round(1)
    # worked example for the model
    ex = [80, 55, 60]
    zs = [(v - mu) / sd for v, mu, sd in zip(ex, m["mean"], m["scale"])]
    zsum = m["intercept"] + sum(cf * z for cf, z in zip(m["coef"], zs))
    pex = 1 / (1 + np.exp(-zsum))

    toc, body = [], []

    def ch(n, title):
        toc.append((1, f"{n}", title, f"CHAPTER {n}"))
        return f'<section class="chapter"><div class="chlabel">CHAPTER {n}</div><h1>{title}</h1>'

    def sec(num, title):
        toc.append((2, num, title, f"{num} {title}"))
        return f"<h2>{num}&nbsp;&nbsp;{title}</h2>"

    def unnum(title, cls="chapter"):
        toc.append((1, "", title, title))
        return f'<section class="{cls}"><h1 class="plain">{title}</h1>'

    B = body.append

    # ------------------------------------------------------------------ abstract
    B(unnum("Abstract") + f"""
<p>Short attendance is usually discovered at the end of a term, when it is too late to do anything about it. By then the
record is final, a student is below the required 75%, and the only options left are condonation or a repeat.</p>
<p>This project tries to find those students earlier. Attendance is stored in an Oracle database with three base tables
(<code>STUDENT</code>, <code>COURSE</code> and <code>ATTENDANCE</code>). When a term is 60% complete (after class 24 of 40), SQL views
turn the raw records into three numbers for every student and course: attendance so far, attendance in the last eight classes,
and the same recent figure averaged over all of the student's courses.</p>
<p>A logistic regression model, trained on terms that have already finished, converts these numbers into the probability that
the student will end the course below 75%. A PL/SQL procedure then reads the probabilities, labels each case HIGH, MEDIUM or LOW
risk, and saves the result in a report table. A view lists the students who need attention and separates those who are already
below 75% from the <i>early warnings</i>: students who still look safe today but are heading below the line.</p>
<p>On the sample data (130 students, 14,160 attendance records) the model is correct for {pct(m['model_acc'], 0)} of finished
student-course pairs under 10-fold cross-validation, against {pct(m['rule_acc'], 0)} for the plain rule &ldquo;already below 75%
at mid-term&rdquo;. More usefully, it picks out {caught} of the {n_hidden} student-course pairs that looked safe at mid-term but still finished below 75%,
which the plain rule cannot do. The same tables, views and model also run live in a web page that needs no installation.</p>
<p class="kw"><b>Keywords:</b> attendance, Oracle SQL, PL/SQL, view, trigger, logistic regression, early warning, risk prediction.</p>
</section>""")

    # ------------------------------------------------------------------ ch 1
    B(ch(1, "Introduction") + sec("1.1", "Background") + """
<p>Most colleges in India set a minimum attendance for every course, commonly 75%. A student who finishes below it can be
barred from the end-semester examination or has to apply for condonation. Attendance is marked every class, so the information
needed to see a problem coming already exists in the college database. In practice it is used mainly for counting: the
percentage is calculated at the end and the problem is noticed when it can no longer be changed.</p>
<p>The two things that make early action possible are the pattern in the data (students who slip tend to slip in every subject,
and tend to keep slipping) and a database that can compute that pattern on demand. This project connects the two.</p>"""
      + sec("1.2", "Problem statement") + f"""
<p>Given the attendance recorded up to the middle of a term, decide for every student and course whether the student is likely
to finish the term below 75%, and present the answer as a report that staff can act on.</p>
<p>A fixed rule such as &ldquo;warn everyone who is below 75% today&rdquo; is easy to write but is blind to the future. It cannot warn a student who is
at 78% and falling, and it keeps warning a student who is at 74% but recovering. The project therefore needs a prediction, not only a count.</p>"""
      + sec("1.3", "Objectives") + """
<ul>
<li>Design a normalised Oracle schema for students, courses and class-by-class attendance, with constraints that keep the data valid.</li>
<li>Use SQL views to build, inside the database, the features a model needs, and to separate finished terms (known outcome) from ongoing terms (outcome to predict).</li>
<li>Train a simple, explainable classification model on the finished terms and measure how well it predicts, using validation that does not flatter it.</li>
<li>Bring the predictions back into Oracle and use PL/SQL (function, trigger, cursor, procedure, <code>MERGE</code>, exception handling) to produce an automated risk report.</li>
<li>Provide an early-warning list that goes beyond what a simple threshold rule can show.</li>
<li>Make the work easy to demonstrate by publishing a working web version.</li>
</ul>"""
      + sec("1.4", "Scope") + """
<p>The project covers one prediction point (after class 24 of 40), three courses, and three departments (CSE, IT, ECE). Prediction is
made per student and course. The data used is generated, not collected from real students (Section 3.6 explains how and why).
The Oracle objects are written for Oracle Database 11g and later. The web version uses SQLite, because Oracle cannot run on an ordinary web host.</p>"""
      + sec("1.5", "Organisation of the report") + """
<p>Chapter 2 gives an overview of the system. Chapter 3 describes the database. Chapter 4 explains the features and the dataset.
Chapter 5 presents the SQL and PL/SQL code. Chapter 6 describes the machine-learning model and how it was evaluated. Chapter 7 shows the
results. Chapter 8 describes the web demonstration. Chapter 9 lists the tests. Chapter 10 discusses limitations and future work, and Chapter 11
concludes. The complete source code is in the appendices.</p></section>""")

    # ------------------------------------------------------------------ ch 2
    B(ch(2, "System Overview") + sec("2.1", "The idea in brief") + """
<p>The system works like a teacher who looks at the register in the middle of the term. The teacher notices how often each student
has attended, whether the last few weeks look worse than the earlier ones, and whether the student is slipping in other subjects too.
From past years the teacher has learned what such patterns usually lead to. The database does the noticing, the model supplies the experience, and
a PL/SQL procedure writes the notes.</p>""" + sec("2.2", "Architecture") + f"""
<figure>{fig_architecture()}<figcaption>Figure 2.1 &nbsp;Data flow of the system. Numbers show the order of the steps.</figcaption></figure>
<p>The database is the centre of the design. Features are computed by SQL views, predictions are stored in a table, and the report is built by a
PL/SQL procedure. Python is used for one step only, fitting and applying the model, because that is where scikit-learn is convenient.
The two sides talk through a CSV file going out and a generated SQL script coming back.</p>""" + sec("2.3", "Technology used") + tbl(
        ["Part", "Technology", "Used for"],
        [["Database", "Oracle SQL and PL/SQL", "Tables, constraints, views, function, trigger, procedure"],
         ["Model", "Python 3, pandas, scikit-learn", "Logistic regression, cross-validation"],
         ["Web demo database", "SQLite (sql.js, compiled to WebAssembly)", "Runs the same tables and views inside the browser"],
         ["Web page", "HTML, CSS, JavaScript", "Dashboard, what-if model, SQL console"],
         ["Hosting", "Vercel (static hosting)", "Publishing the demo at a public address"]], widths=["22%", "36%", "42%"])
      + sec("2.4", "The prediction timeline") + f"""
<p>A term has 40 classes. Predictions are made after class 24. At that moment the first 24 classes are known and the last 16 are not.
For terms that finished in the past, all 40 are known, so the real outcome can be looked up and used to teach the model.</p>
<figure>{fig_timeline()}<figcaption>Figure 2.2 &nbsp;What is known at the prediction point, and what the model has to guess.</figcaption></figure>""" + sec("2.5", "Workflow") + """
<ol>
<li>Attendance is recorded in <code>ATTENDANCE</code> (one row per student, course and class).</li>
<li>View <code>v_student_features</code> computes the three mid-term features; <code>v_final_result</code> finds the end-of-term result of finished terms; <code>v_ml_dataset</code> joins them and attaches the label.</li>
<li><code>04_export_features.sql</code> writes the dataset to <code>features.csv</code>.</li>
<li><code>predict_risk.py</code> trains on rows that have a label, predicts the rows without one, and writes <code>05_load_predictions.sql</code>.</li>
<li>Running that script fills <code>ML_PREDICTION</code> and calls <code>generate_risk_report</code>.</li>
<li>The procedure fills <code>RISK_REPORT</code>; view <code>v_at_risk_students</code> lists who needs attention.</li>
</ol></section>""")

    # ------------------------------------------------------------------ ch 3
    schema_rows = [
        ["STUDENT", "student_id", "NUMBER(6)", "Primary key", "Unique roll of the student"],
        ["", "student_name", "VARCHAR2(60)", "NOT NULL", "Full name"],
        ["", "department", "VARCHAR2(10)", "NOT NULL", "CSE, IT or ECE"],
        ["", "admission_year", "NUMBER(4)", "NOT NULL", "Year of joining"],
        ["COURSE", "course_id", "NUMBER(3)", "Primary key", "Unique course number"],
        ["", "course_name", "VARCHAR2(60)", "NOT NULL", "Name of the course"],
        ["", "total_classes", "NUMBER(3)", "NOT NULL", "Classes in a full term (40)"],
        ["", "midterm_class", "NUMBER(3)", "NOT NULL, CHECK", "Prediction point (24); must be above 8 and below total_classes"],
        ["ATTENDANCE", "student_id", "NUMBER(6)", "PK (part), FK to STUDENT", "Who"],
        ["", "course_id", "NUMBER(3)", "PK (part), FK to COURSE", "Which course"],
        ["", "class_no", "NUMBER(3)", "PK (part)", "Which class of the term"],
        ["", "class_date", "DATE", "NOT NULL", "Date of the class"],
        ["", "status", "CHAR(1)", "NOT NULL, CHECK", "P (present) or A (absent)"],
        ["ML_PREDICTION", "student_id, course_id", "NUMBER", "Composite PK, two FKs", "The pair that was scored"],
        ["", "risk_prob", "NUMBER(5,4)", "NOT NULL, CHECK 0 to 1", "Model probability of finishing below 75%"],
        ["RISK_REPORT", "student_id, course_id", "NUMBER", "Composite PK, two FKs", "The pair that was reported"],
        ["", "attendance_pct", "NUMBER(5,2)", "", "Attendance at the time of the report"],
        ["", "risk_prob", "NUMBER(5,4)", "NOT NULL", "Copied from ML_PREDICTION"],
        ["", "risk_level", "VARCHAR2(6)", "NOT NULL, CHECK", "HIGH, MEDIUM or LOW"],
        ["", "generated_on", "DATE", "NOT NULL", "When the report row was written"]]
    B(ch(3, "Database Design") + sec("3.1", "Requirements") + """
<p>The database must record who attended which class of which course, so that a percentage can be calculated for any student, course or period.
It must keep each model prediction, and the report derived from it, so that results can be queried later like any other data.
It must refuse impossible values such as an attendance mark other than present or absent, a class for a student that does not exist, or a class dated in the future.</p>"""
      + sec("3.2", "Entity-relationship model") + f"""
<figure>{fig_er()}<figcaption>Figure 3.1 &nbsp;ER diagram. PK marks a primary key, FK a foreign key.</figcaption></figure>
<p>One student attends many classes and one course has many classes, so <code>ATTENDANCE</code> sits between them and carries the many-to-many link
(one row per student per class). A student-course pair has at most one prediction and at most one report row, which is why both tables use the pair as their key.</p>"""
      + sec("3.3", "Relational schema") + '<div class="cap">Table 3.1 &nbsp;Tables, columns and constraints</div><div class="compact">' + tbl(
        ["Table", "Column", "Type", "Constraint", "Meaning"], schema_rows, widths=["15%", "18%", "15%", "24%", "28%"]) + "</div>"
      + sec("3.4", "Normalisation") + """
<p><code>STUDENT</code> and <code>COURSE</code> hold one fact per row and every non-key column depends on the key alone, so they are in third normal form (3NF).
In <code>ATTENDANCE</code> the key is (student_id, course_id, class_no) and <code>status</code> depends on all three, which is correct.
The column <code>class_date</code> is different: a class happens on one date for the whole course, so strictly it depends only on (course_id, class_no).
Storing it on every attendance row repeats the date for each student and is a partial dependency, which means the table is only in first normal form.
The repetition was kept deliberately because the future-date trigger works on the row being inserted and queries stay simple.
The clean fix is a separate <code>CLASS_SESSION(course_id, class_no, class_date)</code> table, listed under future work in Chapter 10.</p>
<p><code>RISK_REPORT.attendance_pct</code> can be recomputed from <code>ATTENDANCE</code>, so it is derived data. It is stored on purpose as a snapshot of the percentage at the time the report was produced,
which is what staff want to see even if more classes are marked afterwards.</p>"""
      + sec("3.5", "Integrity constraints") + """
<ul>
<li><b>Primary keys</b> on every table; composite keys on <code>ATTENDANCE</code>, <code>ML_PREDICTION</code> and <code>RISK_REPORT</code>.</li>
<li><b>Foreign keys</b> from <code>ATTENDANCE</code>, <code>ML_PREDICTION</code> and <code>RISK_REPORT</code> to <code>STUDENT</code> and <code>COURSE</code>, so no record can refer to a missing student or course.</li>
<li><b>CHECK constraints</b>: attendance status in (P, A); probability between 0 and 1; risk level in (HIGH, MEDIUM, LOW); the mid-term class must lie between 9 and one less than the total number of classes.</li>
<li><b>NOT NULL</b> on every column that the logic depends on.</li>
<li><b>Trigger</b> <code>trg_attendance_date</code> for the rule that a check constraint cannot express (a comparison with the current date).</li>
</ul>""" + sec("3.6", "Sample data") + f"""
<p>No real student records were used. The data is generated by <code>generate_data.py</code> with a fixed random seed, so the same data is produced every time.
Using generated data avoids privacy problems and lets the pattern be controlled, but it also means the accuracy figures in this report describe the sample, not a real college (see Chapter 10).</p>
<p>Each student is given a base attendance probability between 0.62 and 0.97. About 40% of students are given a &ldquo;drop&rdquo; of 20 to 50 percentage points that grows
gradually from class 10 to class 40, which imitates students who lose interest during the term. For every class, a student is marked present with the resulting probability.
Classes are held on Monday, Wednesday and Friday.</p>
<div class="cap">Table 3.2 &nbsp;Summary of the sample data</div>""" + tbl(
        ["Item", "Value"],
        [["Students", "130 (CSE 43, IT 43, ECE 44)"], ["Courses", "3 (Database Management Systems, Operating Systems, Discrete Mathematics)"],
         ["Finished-term cohort", "100 students, all 40 classes recorded: 12,000 attendance rows, used to train the model"],
         ["Ongoing-term cohort", "30 students, first 24 classes recorded: 2,160 attendance rows, predicted by the model"],
         ["Total attendance rows", "14,160"], ["Date range", "6 January 2025 to 26 September 2025"]], widths=["30%", "70%"]) + "</section>")

    # ------------------------------------------------------------------ ch 4
    B(ch(4, "Features and Dataset") + sec("4.1", "The prediction point") + """
<p>Predicting at the very end would be accurate but useless, and predicting after the first week would be too early to mean anything.
Class 24 of 40 (60% of the term) was chosen because there is enough history to see a trend and still enough time left for a conversation with the student to change the outcome.
The prediction point is stored in <code>COURSE.midterm_class</code>, so it can be changed per course without touching any code.</p>"""
      + sec("4.2", "Features") + '<div class="cap">Table 4.1 &nbsp;The three input features (all computed by SQL, per student and course)</div>' + tbl(
        ["Feature", "Definition", "Why it is included"],
        [["pct_so_far", "Attendance % over classes 1 to 24", "The best single indicator of where the term will end"],
         ["pct_last8", "Attendance % over classes 17 to 24", "Shows the recent direction: a student at 80% overall who attended only half of the last eight classes is in trouble"],
         ["all_courses_l8", "pct_last8 averaged over all of the student's courses", "A student who is slipping usually slips in every subject, so other courses carry information about this one"]],
        widths=["20%", "35%", "45%"]) + sec("4.3", "The label") + """
<p>For a finished term the label is 1 if the student's final attendance (over all 40 classes) is below 75%, and 0 otherwise. For an ongoing term the final attendance does not exist yet, so the label is NULL.
That single property separates the data into rows to learn from and rows to predict, without any manual splitting.</p>"""
      + sec("4.4", "Avoiding data leakage") + """
<p>The model must not be given information from the future. This is guaranteed in two places. First, <code>v_student_features</code> only reads rows with <code>class_no &lt;= midterm_class</code>, so classes 25 to 40 can never reach the features.
Second, the label comes from a separate view, <code>v_final_result</code>, which only exists for pairs that have all 40 classes recorded. Chapter 9 includes a test that flips every class after 24 and confirms the features do not change.</p>"""
      + sec("4.5", "What the data looks like") + f"""
<p>The training set has {len(train)} student-course pairs, exactly {int((y == 0).sum())} that finished at or above 75% and {int((y == 1).sum())} that finished below, so neither class dominates.
Students who ended below 75% were already behind at mid-term, but not all of them: some started well and faded.</p>
<div class="cap">Table 4.2 &nbsp;Average feature values at mid-term, by final outcome</div>""" + tbl(
        ["Final outcome", "pct_so_far", "pct_last8", "all_courses_l8"],
        [["Finished at or above 75%", f"{means.loc[0, 'pct_so_far']}", f"{means.loc[0, 'pct_last8']}", f"{means.loc[0, 'all_courses_l8']}"],
         ["Finished below 75%", f"{means.loc[1, 'pct_so_far']}", f"{means.loc[1, 'pct_last8']}", f"{means.loc[1, 'all_courses_l8']}"]], num=(1, 2, 3),
        widths=["40%", "20%", "20%", "20%"]) + f"""
<figure>{lines_svg}<figcaption>Figure 4.1 &nbsp;Average attendance in each class, split by how the term ended (5-class moving average).
The two groups differ already, and the group that finishes below 75% keeps falling after the prediction point.</figcaption></figure></section>""")

    # ------------------------------------------------------------------ ch 5
    B(ch(5, "SQL and PL/SQL Implementation") + """<p>All objects are in <code>03_plsql.sql</code> (full listing in Appendix B). This chapter explains each one and shows the important parts.</p>"""
      + sec("5.1", "Function: get_attendance_pct") + """
<p>Returns the attendance percentage of one student in one course. It counts the rows and the &lsquo;P&rsquo; rows in a single query, and returns NULL when the student has no rows, which avoids a division by zero and tells the caller that there is nothing to report.
The procedure in Section 5.5 uses it, so the percentage is always calculated in one place.</p>"""
      + code(extract(plsql, "CREATE OR REPLACE FUNCTION", "plsql")) + sec("5.2", "Trigger: trg_attendance_date") + """
<p>A <code>BEFORE INSERT OR UPDATE</code> row-level trigger. If the class date is later than today, it raises error ORA-20001 and the row is rejected. A <code>CHECK</code> constraint cannot do this, because it may not call <code>SYSDATE</code>.</p>"""
      + code(extract(plsql, "CREATE OR REPLACE TRIGGER", "plsql"), True) + sec("5.3", "Views that build the dataset") + """
<p><b>v_student_features</b> computes the three features. The inner query groups by student and course for classes up to the mid-term point and keeps only pairs whose records are complete (<code>HAVING COUNT(*) = midterm_class</code>).
The outer query uses the analytic function <code>AVG(...) OVER (PARTITION BY student_id)</code> to average the recent attendance across all courses of the same student without collapsing the rows.</p>"""
      + code(extract(plsql, "CREATE OR REPLACE VIEW v_student_features", "view")) + """
<p><b>v_final_result</b> gives the end-of-term attendance and appears only for pairs with all 40 classes recorded. <b>v_ml_dataset</b> left-joins the features to that result and turns it into the label, so ongoing pairs get NULL.</p>"""
      + code(extract(plsql, "CREATE OR REPLACE VIEW v_ml_dataset", "view"), True) + sec("5.4", "Procedure: generate_risk_report") + """
<p>The procedure reads every row of <code>ML_PREDICTION</code> through an explicit cursor and, for each pair, looks up the current attendance percentage, assigns a risk level, and writes the result with <code>MERGE</code>.
<code>MERGE</code> updates the row if the pair already has a report and inserts it otherwise, so the procedure can be run again after new predictions without creating duplicates or key errors.
All changes are committed together at the end. If anything fails, the exception handler rolls everything back, prints the message and raises the error again so the caller also sees it.</p>"""
      + '<div class="cap">Table 5.1 &nbsp;Risk levels</div>' + tbl(
        ["Probability of finishing below 75%", "Level"], [["0.70 or higher", "HIGH"], ["0.40 to below 0.70", "MEDIUM"], ["below 0.40", "LOW"]], widths=["60%", "40%"])
      + code(extract(plsql, "CREATE OR REPLACE PROCEDURE", "plsql")) + sec("5.5", "View: v_at_risk_students") + """
<p>Joins the report with the student and course names and keeps the HIGH and MEDIUM rows. The <code>CASE</code> column <code>alert_type</code> splits them in two:
<b>ALREADY BELOW 75</b> for students whose attendance is already under the line, and <b>EARLY WARNING</b> for students who are at or above 75% today but are predicted to fall below it.</p>"""
      + code(extract(plsql, "CREATE OR REPLACE VIEW v_at_risk_students", "view"), True) + sec("5.6", "Database concepts used and where") + tbl(
        ["Concept", "Where it appears"],
        [["Primary key, foreign key, CHECK, NOT NULL", "01_schema.sql, all tables"], ["Aggregate functions with GROUP BY and HAVING", "v_student_features, v_final_result"],
         ["Conditional aggregation (CASE inside SUM / COUNT)", "All feature calculations"], ["Analytic (window) function", "AVG ... OVER (PARTITION BY student_id)"],
         ["Inner join, left join", "Views, v_ml_dataset uses a left join"], ["Subquery in FROM (inline view)", "v_student_features"],
         ["Views", "Four views; the dataset view is built on two other views"], ["Stored function", "get_attendance_pct"], ["Row-level trigger", "trg_attendance_date"],
         ["Stored procedure, explicit cursor, FOR loop", "generate_risk_report"], ["MERGE (upsert)", "generate_risk_report"],
         ["Exception handling, COMMIT, ROLLBACK", "generate_risk_report"], ["NVL, ROUND, TRUNC, SYSDATE, DUAL", "Function, trigger, MERGE"]], widths=["50%", "50%"]) + "</section>")

    # ------------------------------------------------------------------ ch 6
    b0, b1, b2, b3 = m["intercept"], *m["coef"]
    B(ch(6, "Machine Learning Model") + sec("6.1", "Why a model is needed") + f"""
<p>The simple rule &ldquo;flag students who are below 75% now&rdquo; is correct for {pct(m['rule_acc'], 0)} of the finished pairs. It does well because most students who are below 75% at mid-term stay below. Its weakness is built in: it can never flag a student who is currently at or above 75%.
In the training data there are {n_hidden} such student-course pairs, which looked safe at mid-term and still finished below 75%. A model that looks at the recent trend and the other courses has a chance of finding some of them.</p>"""
      + sec("6.2", "Logistic regression") + f"""
<p>Logistic regression was chosen because it is the standard model for a yes/no question, it gives a probability instead of only a label, and it can be explained to a non-technical reader.
It first computes a score as a weighted sum of the inputs, then squeezes the score into a probability between 0 and 1:</p>
<p style="text-align:center"><i>z</i> = b<sub>0</sub> + b<sub>1</sub>x<sub>1</sub> + b<sub>2</sub>x<sub>2</sub> + b<sub>3</sub>x<sub>3</sub> &emsp;&emsp; <i>p</i> = 1 / (1 + e<sup>&minus;z</sup>)</p>
<p>The inputs are first standardised (subtract the mean, divide by the standard deviation) so that the three features, which are on similar but not identical scales, can be compared fairly.
The weights are learned from the training data so that the predicted probabilities match the real outcomes as closely as possible.</p>"""
      + sec("6.3", "Training and prediction") + f"""
<p><code>predict_risk.py</code> reads <code>features.csv</code> and separates the rows into the {len(train)} that have a label (training) and the {len(c['data']) - len(train)} that do not (to be predicted).
A scikit-learn pipeline of <code>StandardScaler</code> followed by <code>LogisticRegression</code> is fitted on the training rows, and the fitted pipeline gives a probability for each unlabelled row.
The probabilities are written to <code>05_load_predictions.sql</code> as INSERT statements followed by a call to <code>generate_risk_report</code>.</p>"""
      + sec("6.4", "Evaluation") + f"""
<p>Testing a model on the data it learned from gives flattering results. To avoid that, <b>10-fold stratified cross-validation</b> was used: the {len(train)} labelled pairs are split into ten parts, and each part is predicted by a model trained on the other nine.
Every prediction therefore comes from a model that has never seen that row. Because each student appears in three courses, the check was repeated with folds that keep all courses of a student together, so that the model is never tested on a student it has partly seen. The result did not change.</p>
<div class="cap">Table 6.1 &nbsp;Accuracy on the {len(train)} finished student-course pairs</div>""" + tbl(
        ["Method", "Accuracy"],
        [["Rule: flag if attendance at mid-term is below 75%", pct(m["rule_acc"])], ["Logistic regression, 10-fold cross-validation", pct(m["model_acc"])],
         ["Logistic regression, folds grouped by student", "88.0%"]], num=(1,), widths=["75%", "25%"]) + f"""
<div class="cap">Table 6.2 &nbsp;Confusion matrices (rows are the real outcome, columns the prediction)</div>
<table class="cm"><thead><tr><th></th><th colspan="2" style="text-align:center">Logistic regression</th><th colspan="2" style="text-align:center">Plain rule</th></tr>
<tr><th></th><th class="n">Predicted safe</th><th class="n">Predicted at risk</th><th class="n">Predicted safe</th><th class="n">Predicted at risk</th></tr></thead><tbody>
<tr><td><b>Really safe</b></td><td class="n">{tn}</td><td class="n">{fp}</td><td class="n">{rtn}</td><td class="n">{rfp}</td></tr>
<tr><td><b>Really below 75%</b></td><td class="n">{fn}</td><td class="n">{tp}</td><td class="n">{rfn}</td><td class="n">{rtp}</td></tr></tbody></table>
<p>For the at-risk class the model has precision {pct(tp / (tp + fp))} (of the pairs it flags, this share really end below 75%) and recall {pct(tp / (tp + fn))} (of the pairs that really end below 75%, this share is flagged).
The plain rule has higher precision ({pct(rtp / (rtp + rfp))}) but much lower recall ({pct(rtp / (rtp + rfn))}).</p>"""
      + sec("6.5", "What the model adds over the rule") + f"""
<p>The overall accuracy gap ({pct(m['model_acc'], 0)} against {pct(m['rule_acc'], 0)}) is small, and it understates the benefit. The useful comparison is on the student-course pairs that the rule is blind to, those that were at or above 75% at mid-term:</p>
<ul>
<li>{n_hidden} of them ended the term below 75%. The rule catches none of these. The model, tested the same cross-validated way, catches <b>{caught}</b> ({pct(caught / n_hidden, 0)}).</li>
<li>The price is false alarms: {false_alarm} of the {n_safe} pairs that looked safe and stayed safe were also flagged ({pct(false_alarm / n_safe, 0)}).</li>
</ul>
<p>Whether this trade is worth it depends on the cost of a warning conversation compared with the cost of a student failing on attendance. For a college a wasted conversation is cheap, which favours the model.</p>"""
      + sec("6.6", "What the model learned") + f"""
<p>Fitted on all {len(train)} labelled pairs, the equation is</p>
<p style="text-align:center"><i>z</i> = {b0:.2f} &minus; {abs(b1):.2f}&middot;z<sub>1</sub> &minus; {abs(b2):.2f}&middot;z<sub>2</sub> &minus; {abs(b3):.2f}&middot;z<sub>3</sub></p>
<p>where z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub> are the standardised values of <code>pct_so_far</code>, <code>pct_last8</code> and <code>all_courses_l8</code> (the means are {m['mean'][0]:.1f}, {m['mean'][1]:.1f}, {m['mean'][2]:.1f} and the standard deviations {m['scale'][0]:.1f}, {m['scale'][1]:.1f}, {m['scale'][2]:.1f}).
All three weights are negative: more attendance lowers the risk, as expected.</p>
<figure>{fig_coef(c)}<figcaption>Figure 6.1 &nbsp;Weights of the fitted model.</figcaption></figure>
<p>Overall attendance so far dominates, and the recent attendance across all courses comes second. The weight of <code>pct_last8</code> for the course itself is small. Once the overall figure and the cross-course trend are known, the last eight classes of one course add little extra, because they are highly correlated with the other two.
The feature was kept because it is cheap and meaningful, but it is not carrying much weight.</p>
<p><b>Worked example.</b> A student with {ex[0]}% attendance so far, {ex[1]}% in the last eight classes and {ex[2]}% in the last eight classes across all courses has standardised inputs {zs[0]:.2f}, {zs[1]:.2f} and {zs[2]:.2f}.
That gives <i>z</i> = {zsum:.2f} and <i>p</i> = {pex:.2f}. The student is above 75% today, but the model puts the chance of finishing below it at {pex * 100:.0f}%, which is a MEDIUM early warning.</p>"""
      + sec("6.7", "Choosing the risk levels") + """
<p>The 0.70 and 0.40 cut-offs were set by judgement, as natural &ldquo;likely&rdquo; and &ldquo;worth a look&rdquo; levels, and were not tuned on the data. Because they live inside the procedure, a department can move them without retraining anything.</p></section>""")

    # ------------------------------------------------------------------ ch 7
    top = rep.sort_values("risk_prob", ascending=False).head(8)
    cprs = pd.crosstab(rep.course_id.map(cou), rep.risk_level).reindex(columns=["HIGH", "MEDIUM", "LOW"]).fillna(0).astype(int)
    B(ch(7, "Results") + sec("7.1", "Report for the ongoing term") + f"""
<p>The ongoing term has 30 students and three courses, which makes {len(rep)} student-course pairs. After the model scored them and <code>generate_risk_report</code> ran, {len(L['HIGH'])} pairs were HIGH risk, {len(L['MEDIUM'])} MEDIUM and {len(L['LOW'])} LOW.
{n_flag_students} of the 30 students have at least one flagged course, and {n_high_students} have at least one HIGH risk course.</p>
<figure>{levels_svg}<figcaption>Figure 7.1 &nbsp;Student-course pairs by risk level, split by whether attendance is already below 75% today.</figcaption></figure>
<p>Almost all HIGH cases are already below 75%, which is what one would expect. The blue segments in the HIGH and MEDIUM bars are the early warnings: {len(early)} pairs that are at or above 75% today and still flagged.</p>"""
      + sec("7.2", "Risk by course") + '<div class="cap">Table 7.1 &nbsp;Number of pairs at each level, per course</div>' + tbl(
        ["Course", "HIGH", "MEDIUM", "LOW"], [[n, r.HIGH, r.MEDIUM, r.LOW] for n, r in cprs.iterrows()], num=(1, 2, 3), widths=["46%", "18%", "18%", "18%"])
      + sec("7.3", "The highest-risk students") + '<div class="cap">Table 7.2 &nbsp;First rows of v_at_risk_students, highest probability first</div>' + tbl(
        ["Student", "Course", "Attendance", "Risk", "Level"],
        [[stu[r.student_id], cou[r.course_id], f"{r.attendance_pct:.1f}%", f"{r.risk_prob * 100:.1f}%", r.risk_level] for r in top.itertuples()], num=(2, 3),
        widths=["24%", "34%", "14%", "14%", "14%"]) + sec("7.4", "Early warnings") + f"""
<p>These are the cases that a threshold rule would miss. The students are at or just above the line today (between {early.attendance_pct.min():.1f}% and {early.attendance_pct.max():.1f}%), and the model sees a weak recent trend. There are {len(early)} such pairs; the six with the highest probability are shown.</p>
<div class="cap">Table 7.3 &nbsp;Early warnings, highest probability first</div>""" + tbl(
        ["Student", "Course", "Attendance", "Risk", "Level"],
        [[stu[r.student_id], cou[r.course_id], f"{r.attendance_pct:.1f}%", f"{r.risk_prob * 100:.1f}%", r.risk_level] for r in early.head(6).itertuples()], num=(2, 3),
        widths=["24%", "34%", "14%", "14%", "14%"]) + sec("7.5", "Distribution of the predictions") + f"""
<figure>{hist_svg}<figcaption>Figure 7.2 &nbsp;Predicted probabilities for the {len(rep)} ongoing pairs.</figcaption></figure>
<p>Most predictions are confident, close to 0 or close to 1, and only {len(L['MEDIUM'])} fall in the MEDIUM band. This suggests the sample data separates the two groups fairly clearly. Real data would probably produce more cases in the middle, which is where the MEDIUM level would be most useful.</p>"""
      + "</section>")

    # ------------------------------------------------------------------ ch 8
    B(ch(8, "Web Demonstration") + sec("8.1", "Purpose") + """
<p>Oracle needs a server, an installation and a licence, so a reviewer cannot simply click a link to see an Oracle project work. To make the project easy to see, a web version was built and published. It is a demonstration of the same logic, and the Oracle scripts remain the submitted implementation.</p>
<p style="text-align:center;font-size:12pt"><b>https://attendance-risk-prediction.vercel.app</b></p>"""
      + sec("8.2", "What the page offers") + """
<ul>
<li>The headline numbers of the project and a short explanation of how it works.</li>
<li>The at-risk list as a table that can be filtered (all, early warning, already below 75%) and searched by name. Selecting a row draws that student's first 24 classes as green and red squares for each course.</li>
<li>A &ldquo;Try the model&rdquo; panel with three sliders. It evaluates the fitted equation from Section 6.6 in the browser and shows the probability and risk level.</li>
<li>A SQL console connected to a real database loaded in the page, with the demo queries preset. Any query can be typed, and the tables and views can be explored.</li>
<li>The Oracle source files (schema, PL/SQL, export script, Python script) as read-only tabs.</li>
</ul>""" + sec("8.3", "How it is built") + """
<p>The database runs in the browser through <b>sql.js</b>, which is SQLite compiled to WebAssembly. <code>build_site.py</code> generates the database file from the same sample data, creates the views by reading them directly out of <code>03_plsql.sql</code> (changing only the integer division to decimal division, which SQLite needs), runs the real <code>predict_risk.py</code> on the exported dataset, loads its predictions, and builds the report table with the same thresholds as the PL/SQL procedure.
The script also checks that the counts it produces (300 training pairs, 50 flagged, 11 early warnings) match the figures in this report, and stops if they ever differ. The folder is deployed as a static site on Vercel.</p>"""
      + """<p>The differences from the Oracle project are small and deliberate. The website uses SQLite instead of Oracle, shows the function, trigger and procedure as source and repeats their logic in SQL and JavaScript, and needs no installation.</p>""" + "</section>")

    # ------------------------------------------------------------------ ch 9
    B(ch(9, "Testing and Validation") + """<p>Tests T1 to T4 are automated checks run on the actual data (the script that produced this report runs them every time). Tests T5 to T9 are checked in Oracle with the statements S1 to S5 shown below the table, and their expected results are the Oracle error numbers and values listed.</p>"""
      + '<div class="cap">Table 9.1 &nbsp;Test cases</div><div class="compact">' + tbl(
        ["ID", "What is tested", "Expected result", "Result / check"],
        [["T1", "Features from the views match an independent recalculation in Python", "Identical values", f"Max difference {chk['t1_diff']:.3f} over {chk['t1_rows']} rows (rounding only). Passed"],
         ["T2", "Finished terms have a label, ongoing terms do not", f"{chk['t2_train']} labelled, {chk['t2_ongoing']} unlabelled", "Passed"],
         ["T3", "No leakage: reverse every attendance mark after class 24 and recompute the features", "Features unchanged", f"Unchanged for all {chk['t3_n']} pairs. Passed"],
         ["T4", "Risk level matches the probability thresholds", "0 mismatches", f"0 mismatches in {chk['t4_n']} rows. Passed"],
         ["T5", "Trigger rejects a class dated in the future", "ORA-20001", "Check with statement S1 in Oracle"],
         ["T6", "CHECK constraint rejects status other than P or A", "ORA-02290", "Check with statement S2 in Oracle"],
         ["T7", "Foreign key rejects a student that does not exist", "ORA-02291", "Check with statement S3 in Oracle"],
         ["T8", "Function returns NULL for a student with no records", "NULL", "Check with statement S4 in Oracle"],
         ["T9", "Running generate_risk_report twice does not duplicate rows", "Row count unchanged", "Check with statement S5 in Oracle"]],
        widths=["7%", "37%", "22%", "34%"]) + "</div>"
      + """<p>Test T3 matters most for the honesty of the results. It shows that the numbers the model sees cannot be influenced by anything that happens after the prediction point, so the reported accuracy is a prediction of the future and not a restatement of the past.</p>"""
      + code("""-- S1  trigger
INSERT INTO attendance VALUES (1001, 1, 99, SYSDATE + 5, 'P');
-- S2  CHECK constraint
INSERT INTO attendance VALUES (1001, 1, 99, DATE '2025-01-01', 'X');
-- S3  foreign key
INSERT INTO attendance VALUES (9999, 1, 1, DATE '2025-01-06', 'P');
-- S4  function on a student with no rows
SELECT get_attendance_pct(9999, 1) FROM dual;
-- S5  idempotence
SELECT COUNT(*) FROM risk_report;
BEGIN generate_risk_report; END;
/
SELECT COUNT(*) FROM risk_report;""", True) + "</section>")

    # ------------------------------------------------------------------ ch 10
    B(ch(10, "Limitations and Future Scope") + sec("10.1", "Limitations") + """
<ul>
<li><b>Generated data.</b> The accuracy figures belong to the sample data. The pattern was built into the generator, so a real college would likely give lower and noisier numbers.</li>
<li><b>One prediction point and three features.</b> Everything is predicted after class 24, from attendance alone. Marks, leave records, timetable effects and similar information are not used.</li>
<li><b>Model outside the database.</b> Training happens in Python, and the database receives the results through a file. This keeps the model simple to inspect but adds a manual step.</li>
<li><b>Hand-picked thresholds.</b> The risk levels were not tuned against the cost of false alarms.</li>
<li><b>Partial dependency</b> of <code>class_date</code> in <code>ATTENDANCE</code> (Section 3.4).</li>
<li><b>Web demo uses SQLite.</b> The PL/SQL objects are not executed on the website.</li>
<li><b>Fairness was not examined.</b> The model uses only attendance numbers, but a real deployment would have to check that it does not systematically flag a group of students for reasons such as illness or travel.</li>
</ul>""" + sec("10.2", "Future scope") + """
<ul>
<li>Load real, anonymised attendance and re-evaluate, ideally training on earlier terms and testing on a later one.</li>
<li>Re-run the prediction every week with the data available at that time, instead of once.</li>
<li>Train the model inside Oracle with its built-in machine-learning package, which removes the CSV step.</li>
<li>Schedule <code>generate_risk_report</code> with <code>DBMS_SCHEDULER</code> and send the HIGH list to mentors by e-mail.</li>
<li>Add a <code>CLASS_SESSION</code> table so each class date is stored once, which brings <code>ATTENDANCE</code> to third normal form.</li>
<li>Tune the risk thresholds from the cost of a warning compared with the cost of a missed student.</li>
</ul></section>""")

    # ------------------------------------------------------------------ ch 11
    B(ch(11, "Conclusion") + f"""
<p>The project shows that an ordinary relational database can be turned into an early-warning tool with a small amount of machine learning. Attendance records are turned into features by SQL views, a logistic regression model scores each student and course, and a PL/SQL procedure converts the scores into a report that is stored, queryable and safe to regenerate.</p>
<p>On the sample data the model is correct for {pct(m['model_acc'], 0)} of finished pairs, and, more importantly, it finds {caught} of the {n_hidden} student-course pairs that looked safe at mid-term but ended below 75%. That is the part of the problem a simple threshold cannot address, and it was the reason for building the prediction.</p>
<p>The design keeps the database in charge of the data, the logic and the report, and uses Python only where it is clearly better. Along the way the project made use of keys and constraints, normalisation, joins, grouping, window functions, views, a function, a trigger, a cursor-based procedure, <code>MERGE</code> and transaction control. The published web version lets anyone see the same results without installing anything.</p></section>""")

    # ------------------------------------------------------------------ references
    refs = ["R. Elmasri and S. B. Navathe, <i>Fundamentals of Database Systems</i>, 7th ed., Pearson, 2016.",
            "A. Silberschatz, H. F. Korth and S. Sudarshan, <i>Database System Concepts</i>, 7th ed., McGraw-Hill, 2019.",
            "Oracle Corporation, <i>Oracle Database SQL Language Reference</i> and <i>PL/SQL Language Reference</i>, Oracle Help Center, docs.oracle.com.",
            "D. W. Hosmer, S. Lemeshow and R. X. Sturdivant, <i>Applied Logistic Regression</i>, 3rd ed., Wiley, 2013.",
            "F. Pedregosa et al., &ldquo;Scikit-learn: Machine Learning in Python&rdquo;, <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825&ndash;2830, 2011.",
            "W. McKinney, &ldquo;Data Structures for Statistical Computing in Python&rdquo;, <i>Proceedings of the 9th Python in Science Conference</i>, pp. 56&ndash;61, 2010.",
            "SQLite documentation, sqlite.org; sql.js (SQLite compiled to WebAssembly), github.com/sql-js/sql-js.",
            "Vercel documentation, vercel.com/docs."]
    B(unnum("References") + '<ol class="refs">' + "".join(f"<li>{r}</li>" for r in refs) + "</ol></section>")

    # ------------------------------------------------------------------ appendices
    B(unnum("Appendix A: How to Run the Project") + """
<p>All files are in one folder. Run the SQL scripts in SQL*Plus or SQL Developer, as the same Oracle user, from inside that folder.</p>
<table><thead><tr><th style="width:6%">Step</th><th style="width:34%">Command</th><th>What it does</th></tr></thead><tbody>
<tr><td>1</td><td><code>@01_schema.sql</code></td><td>Creates the five tables with their constraints (safe to run again)</td></tr>
<tr><td>2</td><td><code>@02_sample_data.sql</code></td><td>Loads 130 students and 14,160 attendance rows</td></tr>
<tr><td>3</td><td><code>@03_plsql.sql</code></td><td>Creates the function, trigger, procedure and views</td></tr>
<tr><td>4</td><td><code>@04_export_features.sql</code></td><td>Writes <code>features.csv</code> from the dataset view</td></tr>
<tr><td>5</td><td><code>python predict_risk.py</code></td><td>Trains the model, prints the accuracy, writes <code>05_load_predictions.sql</code></td></tr>
<tr><td>6</td><td><code>@05_load_predictions.sql</code></td><td>Loads the probabilities and runs <code>generate_risk_report</code></td></tr>
<tr><td>7</td><td><code>@06_demo_queries.sql</code></td><td>Shows the report and the early warnings</td></tr></tbody></table>
<p style="text-align:left">Python needs the packages <code>pandas</code> and <code>scikit-learn</code>. <code>generate_data.py</code> re-creates <code>02_sample_data.sql</code>, and <code>build_site.py</code> rebuilds the web version.</p>
<div class="cap">Files in the project</div>""" + tbl(
        ["File", "Purpose"],
        [["01_schema.sql", "Tables and constraints"], ["02_sample_data.sql", "Generated sample data (about 1 MB, not printed here)"], ["03_plsql.sql", "Function, trigger, views, procedure"],
         ["04_export_features.sql", "Exports the dataset to CSV"], ["05_load_predictions.sql", "Created by predict_risk.py"], ["06_demo_queries.sql", "Queries for demonstration"],
         ["generate_data.py", "Creates the sample data"], ["predict_risk.py", "Model training and prediction"], ["build_site.py", "Builds the web version"]], widths=["32%", "68%"]) + "</section>")

    listings = [("B.1", "01_schema.sql"), ("B.2", "03_plsql.sql"), ("B.3", "predict_risk.py"), ("B.4", "generate_data.py"), ("B.5", "04_export_features.sql"), ("B.6", "06_demo_queries.sql")]
    B(unnum("Appendix B: Source Code") + "".join(
        f"<h2 class='ap'>{n}&nbsp;&nbsp;{fn}</h2>{code(read(fn))}" for n, fn in listings) + "</section>")
    # ------------------------------------------------------------------ cover, certificate, acknowledgement, contents
    cover = f"""
<section class="cover">
 <div class="frame">
  <div class="inst">Institute of Engineering<br>and Management</div>
  <div class="city">Kolkata</div>
  <div class="rule"></div>
  <div class="kind">DBMS Lab &nbsp;&middot;&nbsp; PCCCS591<br>Project Report</div>
  <h1 class="ctitle">AI-Based Student Attendance<br>Risk Prediction System</h1>
  <p class="csub">Predicting at mid-term which students will finish a course below 75% attendance, using Oracle SQL, PL/SQL and logistic regression</p>
  <div class="rule short"></div>
  <div class="by">Submitted by</div>
  <div class="who">{NAME}</div>
  <table class="id">
   <tr><td>Roll No.</td><td>{ROLL}</td></tr>
   <tr><td>Enrollment No.</td><td>{ENROLL}</td></tr>
   <tr><td>Programme</td><td>B.Tech CSE (IoT, CS, BT)</td></tr>
   <tr><td>Year / Semester</td><td>3rd Year, Semester 5</td></tr>
   <tr><td>Course</td><td>DBMS Lab (PCCCS591)</td></tr>
  </table>
  <div class="session">Academic Session 2026&ndash;27</div>
 </div>
</section>
<section class="bare front">
 <h1 class="plain">Certificate</h1>
 <p class="cert">This is to certify that the project report entitled <b>&ldquo;{TITLE}&rdquo;</b> is a bonafide record of the work carried out by
 <b>{NAME}</b> (Roll No. {ROLL}, Enrollment No. {ENROLL}), a student of B.Tech in Computer Science and Engineering (IoT, CS, BT), 3rd Year, Semester 5,
 at the Institute of Engineering and Management, Kolkata, for the course <b>DBMS Lab (PCCCS591)</b> in the academic session 2026&ndash;27.</p>
 <div class="sigs"><div><span></span>Faculty In-charge<br>DBMS Lab</div><div><span></span>Head of the Department</div><div><span></span>Examiner</div></div>
 <div class="date">Date: ____________________</div>
</section>
<section class="bare front">
 <h1 class="plain">Acknowledgement</h1>
 <p class="cert">I would like to thank the faculty of the DBMS Lab for the guidance and the freedom to choose a project that joins database work with a little machine learning.
 The idea of treating the attendance register as a source of early warnings came out of discussions during the lab sessions.</p>
 <p class="cert">I am grateful to the Department of Computer Science and Engineering and to the Institute of Engineering and Management, Kolkata, for the laboratory facilities,
 and to my classmates and family for their patience while the project was taking shape.</p>
 <p class="sign">{NAME}<br><span>Roll No. {ROLL}</span></p>
</section>"""

    def toc_html():
        rows = []
        for lvl, num, title, key in toc:
            pg = pages.get(key, "")
            label = (f"<span class='tn'>{num}</span>" if num else "") + esc(title)
            rows.append(f"<div class='tr l{lvl}'><span class='tt'>{label}</span><span class='dots'></span><span class='tp'>{pg}</span></div>")
        return ('<section class="chapter"><h1 class="plain">Contents</h1><div class="toc">' + "".join(rows) + "</div></section>")

    css = base_css("Attendance Risk Prediction System  |  Shraddha Pandey", "Georgia, 'Times New Roman', serif", "Georgia, serif") + f"""
body {{ text-align: justify; }}
.chapter {{ break-before: page; }}
.chlabel {{ font: 600 9.5pt Calibri, sans-serif; letter-spacing: .22em; color: {MUTED}; margin-top: 6mm; text-align: left; }}
h1 {{ font-size: 25pt; line-height: 1.15; margin: 1mm 0 7mm; padding-bottom: 4mm; border-bottom: 1.2pt solid {NAVY}; text-align: left; }}
h1.plain {{ margin-top: 10mm; }}
h2 {{ font-size: 13.5pt; margin: 7mm 0 2.5mm; text-align: left; }}
h2.ap {{ font-size: 11.5pt; margin: 6mm 0 1mm; }}
ul, ol {{ margin: 0 0 3mm; padding-left: 6mm; }} li {{ margin-bottom: 1.4mm; }}
.refs li {{ margin-bottom: 2.4mm; }}
.compact table {{ font-size: 8.8pt; }} .compact td {{ padding: 1mm 2.5mm; }}
.kw {{ margin-top: 6mm; padding-top: 3mm; border-top: .5pt solid {GRID}; }}
sub, sup {{ line-height: 0; }}
td, th {{ text-align: left; }} td.n, th.n {{ text-align: right; }}
table.cm td, table.cm th {{ text-align: center; }} table.cm td:first-child {{ text-align: left; }}
.front {{ break-before: page; page: bare; }}
.cert {{ font-size: 12pt; line-height: 1.8; margin: 8mm 0; }}
.sigs {{ display: flex; justify-content: space-between; margin-top: 55mm; text-align: center; font-size: 10pt; }}
.sigs div {{ width: 30%; }} .sigs span {{ display: block; border-top: .8pt solid {INK}; margin-bottom: 2mm; }}
.date {{ margin-top: 14mm; font-size: 10.5pt; }}
.sign {{ margin-top: 20mm; text-align: right; font-size: 12pt; }} .sign span {{ font-size: 10pt; color: {MUTED}; }}
.toc {{ margin-top: 6mm; }}
.tr {{ display: flex; align-items: baseline; font-size: 10pt; padding: .55mm 0; }}
.tr.l1 {{ font-weight: bold; margin-top: 1.8mm; }} .tr.l2 {{ padding-left: 9mm; color: #333; font-size: 9.5pt; }}
.tn {{ display: inline-block; min-width: 9mm; }} .l2 .tn {{ min-width: 10mm; }}
.dots {{ flex: 1; border-bottom: 1pt dotted #9aa3af; margin: 0 2mm; transform: translateY(-1mm); }} .tp {{ min-width: 6mm; text-align: right; }}
.cover {{ height: 296mm; width: 210mm; padding: 13mm; break-after: page; }}
.frame {{ height: 100%; border: 1.6pt solid {NAVY}; outline: .5pt solid {NAVY}; outline-offset: -4mm; padding: 17mm 14mm 0; text-align: center; position: relative; }}
.inst {{ font: 600 16pt Georgia, serif; letter-spacing: .12em; text-transform: uppercase; color: {NAVY}; line-height: 1.35; }}
.city {{ font: 11pt Georgia, serif; letter-spacing: .5em; color: {MUTED}; margin-top: 2mm; text-transform: uppercase; }}
.rule {{ height: 0; border-top: .8pt solid {NAVY}; margin: 9mm auto; width: 60%; }} .rule.short {{ width: 18%; margin: 8mm auto; }}
.kind {{ font: 600 11pt Calibri, sans-serif; letter-spacing: .24em; text-transform: uppercase; color: {MUTED}; line-height: 1.9; }}
.ctitle {{ font: bold 25pt/1.2 Georgia, serif; color: {INK}; border: 0; text-align: center; margin: 9mm 0 5mm; padding: 0; }}
.csub {{ font: italic 11.5pt/1.55 Georgia, serif; color: {MUTED}; max-width: 118mm; margin: 0 auto; text-align: center; }}
.by {{ font: 600 9.5pt Calibri, sans-serif; letter-spacing: .24em; text-transform: uppercase; color: {MUTED}; }}
.who {{ font: bold 22pt Georgia, serif; color: {NAVY}; margin: 2mm 0 6mm; }}
table.id {{ width: 98mm; margin: 0 auto; font-size: 10.5pt; }} table.id td {{ padding: 1.7mm 1mm; border-bottom: .4pt solid {GRID}; text-align: left; }}
table.id tr:last-child td {{ border-bottom: 0; }} table.id td:first-child {{ color: {MUTED}; width: 36%; }} table.id td:last-child {{ font-weight: bold; }}
table.id {{ border-top: .8pt solid {NAVY}; border-bottom: .8pt solid {NAVY}; }}
.session {{ position: absolute; bottom: 17mm; left: 0; right: 0; font: 600 10.5pt Calibri, sans-serif; letter-spacing: .2em; text-transform: uppercase; color: {MUTED}; }}
"""
    html_doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}: Project Report</title><style>{css}</style></head><body>'
                + cover + toc_html() + "".join(body) + "</body></html>")
    return html_doc, toc
