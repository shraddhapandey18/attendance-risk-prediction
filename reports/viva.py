"""Builds the viva guide HTML. Author: Shraddha Pandey"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import *

TITLE = "AI-Based Student Attendance Risk Prediction System"
NAME, ROLL, ENROLL = "Shraddha Pandey", "07", "12024052017024"
MARKER = "This guide has"
ACCENT = "#b4470f"
LV = {"E": ("Easy", "easy"), "M": ("Medium", "med"), "T": ("Tricky", "hard")}


def build(c, pages=None):
    pages = pages or {}
    m, rep, train, y, pred, rule = c["model"], c["rep"], c["train"], c["y"], c["pred"], c["rule"]
    cm, cr = confusion_matrix(y, pred), confusion_matrix(y, rule)
    tn, fp, fn, tp = cm.ravel()
    rtn, rfp, rfn, rtp = cr.ravel()
    hid = ((train.pct_so_far >= 75) & (y == 1)).values
    safe = ((train.pct_so_far >= 75) & (y == 0)).values
    n_hid, caught = int(hid.sum()), int(pred[hid].sum())
    n_safe, fa = int(safe.sum()), int(pred[safe].sum())
    flagged = rep[rep.risk_level != "LOW"]
    early = flagged[flagged.attendance_pct >= 75]
    nH, nM, nL = (int((rep.risk_level == k).sum()) for k in ("HIGH", "MEDIUM", "LOW"))
    n_stu = flagged.student_id.nunique()
    b0, (b1, b2, b3) = m["intercept"], m["coef"]

    toc, body = [], []
    counter = {"n": 0}

    def section(letter, title, intro):
        toc.append((1, letter, title, title))
        return (f'<section class="chapter opener"><div class="big">{letter}</div><div class="slabel">SECTION {letter}</div>'
                f'<h1>{title}</h1><p class="intro">{intro}</p>')

    def Q(level, q, a, more=None, letter=""):
        counter["n"] += 1
        lab, cls = LV[level]
        qn = f"{letter}{counter['n']}"
        extra = f'<div class="more"><b>If they ask more:</b> {more}</div>' if more else ""
        return (f'<div class="q {cls}"><div class="qh"><span class="qn">{qn}</span><span class="lvl">{lab}</span></div>'
                f'<div class="qt">{q}</div><div class="ans">{a}</div>{extra}</div>')

    def block(letter, title, intro, items):
        counter["n"] = 0
        out = section(letter, title, intro)
        for it in items:
            out += Q(*it[:3], more=(it[3] if len(it) > 3 else None), letter=letter)
        toc[-1] = (1, letter, f"{title}", title)
        return out + "</section>"

    def sql(s):
        return f'<pre>{esc(s.strip())}</pre>'

    # ---------------------------------------------------------------- read this first
    toc.append((1, "", "Read this first", "Read this first"))
    body.append(f"""
<section class="chapter"><h1 class="plain">Read this first</h1>
<p class="lead">This guide has every question an examiner is likely to ask about the project, with an answer you can say in your own words.
Questions are marked <span class="tag easy">Easy</span> <span class="tag med">Medium</span> <span class="tag hard">Tricky</span>.
Learn the Easy ones until they come out without thinking, understand the Medium ones, and read the Tricky ones twice, because that is where marks are won.</p>

<h2>How to use it</h2>
<ol>
<li>Read the 60-second summary below and say it aloud three times.</li>
<li>Memorise the numbers on the next page. Quoting exact figures makes an answer sound confident.</li>
<li>Go through the sections in order. Cover the answer, say yours, then compare.</li>
<li>Run the project once yourself (Section G has a demo script) so that nothing on screen surprises you.</li>
</ol>

<h2>The 60-second summary</h2>
<div class="pitch">
<p>&ldquo;My project predicts which students will finish a course with attendance below 75%, so they can be helped early.
Attendance is stored in Oracle tables. In the middle of the term, after class 24 of 40, SQL views calculate three things for each student and course: attendance so far,
attendance in the last eight classes, and the recent attendance across all of the student's courses.</p>
<p>A logistic regression model, trained on terms that have already finished, turns those three numbers into a probability of finishing below 75%.
A PL/SQL procedure reads those probabilities, marks each case HIGH, MEDIUM or LOW, and saves a report. A view then lists the students who need attention.</p>
<p>The useful part is the early warning: students who are still above 75% today but are heading below it. A simple rule cannot find those. On my sample data the model is {pct(m['model_acc'], 0)} accurate
against {pct(m['rule_acc'], 0)} for the simple rule, and it finds {caught} of the {n_hid} student-course cases that looked safe at mid-term but still ended below 75%.&rdquo;</p></div>

<h2>Three rules for the viva</h2>
<ul>
<li><b>Be honest about the data.</b> It is generated, not real. Say so before you are asked; it shows that you understand it (see F1).</li>
<li><b>Answer the question that was asked, then stop.</b> Two or three sentences is enough. They will ask for more if they want it.</li>
<li><b>If you do not know, say what you do know.</b> &ldquo;I did not use that, but the closest thing I used is ...&rdquo; is a much better answer than guessing.</li>
</ul></section>

<section class="chapter"><h1 class="plain">Numbers to remember</h1>
<p class="muted">Every figure below comes from the actual data and code.</p>
{tbl2([
 ("Students", "130 (100 from a finished term, 30 in the ongoing term), 3 courses"),
 ("Attendance rows", "14,160 (12,000 finished + 2,160 ongoing)"),
 ("Classes per term", "40. The prediction is made after class 24 (60% of the term)"),
 ("Attendance limit", "75%"),
 ("Features", "3: attendance so far, last 8 classes, last 8 classes across all courses"),
 ("Training data", f"{len(train)} student-course pairs, {int((y == 0).sum())} safe and {int((y == 1).sum())} at risk"),
 ("To predict", f"{len(rep)} pairs (30 students x 3 courses)"),
 ("Model", "Logistic regression, checked with 10-fold cross-validation"),
 ("Accuracy", f"{pct(m['model_acc'], 0)} for the model, {pct(m['rule_acc'], 0)} for the simple rule"),
 ("Student-course pair", "One student in one course. 100 finished students x 3 courses = 300 pairs. The model works on pairs, not on students."),
 ("Hidden cases", f"{n_hid} pairs were at or above 75% at mid-term and still ended below it. Model found {caught} of them. Rule found 0."),
 ("False alarms", f"{fa} of the {n_safe} pairs that looked safe and stayed safe were flagged ({pct(fa / n_safe, 0)})"),
 ("Risk levels", f"HIGH 0.7 and above ({nH} pairs), MEDIUM 0.4 to 0.7 ({nM}), LOW below 0.4 ({nL})"),
 ("Flagged", f"{len(flagged)} pairs flagged HIGH or MEDIUM, from {n_stu} different students. {len(early)} are early warnings."),
 ("Database objects", "5 tables, 4 views, 1 function, 1 trigger, 1 procedure"),
 ("Website", "attendance-risk-prediction.vercel.app")])}
</section>""")

    toc.append((1, "", "Numbers to remember", "Numbers to remember"))
    # ---------------------------------------------------------------- A
    body.append(block("A", "About the project", "The opening questions. Examiners start here to see whether you can explain the idea in plain words.", [
        ("E", "What is your project about?",
         "It predicts which students are likely to finish a course below 75% attendance, using attendance data stored in Oracle and a machine-learning model, so that teachers can speak to them before it is too late."),
        ("E", "What problem does it solve?",
         "Short attendance is normally noticed at the end of the term, when nothing can be changed. The project looks at the middle of the term and warns early."),
        ("E", "Explain how it works, step by step.",
         "<ol><li>Attendance for each class is stored in the <code>ATTENDANCE</code> table.</li><li>After class 24, SQL views calculate three numbers per student and course.</li>"
         "<li>A model trained on past terms turns the numbers into a probability.</li><li>A PL/SQL procedure labels each case HIGH, MEDIUM or LOW and saves it in <code>RISK_REPORT</code>.</li>"
         "<li>A view shows the students who need attention.</li></ol>"),
        ("E", "What is the input and what is the output?",
         "Input: the attendance marks (present or absent) of each student in each course, up to class 24. Output: for every student and course, a probability of finishing below 75%, a risk level, and a list of students to act on."),
        ("E", "Why 75%?",
         "It is the usual minimum attendance in colleges, so it is the line that matters to students.",
         "The number 75 is written in two views, in the label (<code>final_pct &lt; 75</code>) and in the alert type (<code>attendance_pct &gt;= 75</code>). To change the limit I would change it in those two places."),
        ("M", "What does &ldquo;AI-based&rdquo; mean in your project?",
         "It means machine learning. The system learns a pattern from past terms (which attendance patterns led to short attendance) and applies it to the current term. It is a prediction model, not a chatbot."),
        ("M", "What is an &ldquo;early warning&rdquo;?",
         f"A student who is at or above 75% today but whom the model expects to finish below it. The plain rule &ldquo;below 75% now&rdquo; can never catch these. In my results there are {len(early)} of them."),
        ("E", "Why did you choose Oracle?",
         "The lab course is about Oracle SQL and PL/SQL, and Oracle lets me keep the data, the logic and the report inside the database. Only the model training runs outside, in Python."),
        ("E", "Which technologies did you use?",
         "Oracle SQL and PL/SQL for the database part, Python with pandas and scikit-learn for the model, and HTML, JavaScript and SQLite (through sql.js) for the web demo, hosted on Vercel."),
        ("M", "How is this different from just calculating the attendance percentage?",
         "A percentage only describes the past. My project predicts the end-of-term result from the middle of the term. It also looks at the recent trend and at the student's other courses, which a percentage does not."),
        ("E", "Who would use this system?",
         "Class teachers, mentors and the department head, who need a short list of students to talk to."),
        ("M", "What is new or different in your project?",
         "The prediction is stored back in the database and turned into a report by PL/SQL, so it is queryable like any other data. The model also finds students that a threshold rule misses."),
    ]))

    # ---------------------------------------------------------------- B
    body.append(block("B", "Database design and SQL", "Keys, normalisation, views and the SQL features used in the project.", [
        ("E", "Which tables did you create?",
         "Five: <code>STUDENT</code>, <code>COURSE</code>, <code>ATTENDANCE</code>, <code>ML_PREDICTION</code> and <code>RISK_REPORT</code>."),
        ("E", "What is a primary key? Which keys did you use?",
         "A column (or set of columns) that identifies each row uniquely and is never NULL. <code>STUDENT</code> uses <code>student_id</code> and <code>COURSE</code> uses <code>course_id</code>. The other three tables use a combination of columns."),
        ("M", "Why does ATTENDANCE have a composite primary key?",
         "One row means &ldquo;this student, in this course, in this class&rdquo;. No single column identifies that, but (student_id, course_id, class_no) does, and it also stops the same class being marked twice for a student."),
        ("E", "What is a foreign key and why do you need it?",
         "A column that must match a primary key in another table. Here it makes sure attendance cannot be stored for a student or course that does not exist."),
        ("E", "Which constraints did you use?",
         "Primary keys, foreign keys, NOT NULL, and CHECK constraints: status must be P or A, probability must be between 0 and 1, risk level must be HIGH, MEDIUM or LOW, and the mid-term class must be above 8 and below the total number of classes."),
        ("T", "Is your database normalised? Which normal form?",
         "<code>STUDENT</code> and <code>COURSE</code> are in 3NF. <code>ATTENDANCE</code> is strictly only in 1NF, because <code>class_date</code> depends on (course_id, class_no) and not on the student, so the date is repeated for every student. I kept it that way on purpose: the trigger checks the date on the row being inserted, and queries stay simple.",
         "The fix is a <code>CLASS_SESSION(course_id, class_no, class_date)</code> table. I have listed it as future work."),
        ("E", "Explain 1NF, 2NF and 3NF in simple words.",
         "<b>1NF:</b> every cell holds one value, no lists. <b>2NF:</b> in a table with a composite key, every other column depends on the whole key, not on a part of it. <b>3NF:</b> no column depends on another non-key column."),
        ("M", "Explain your ER diagram.",
         "One student attends many classes, and one course has many classes, so <code>ATTENDANCE</code> sits between them. A student-course pair has at most one prediction and one report row, which is why those two tables use the pair as their key."),
        ("T", "RISK_REPORT stores attendance_pct, which can be calculated. Isn't that redundant?",
         "Yes, it is derived data, and I stored it on purpose. The report should show the percentage at the time it was produced, even if more classes are marked later. It is a snapshot, like a printed report."),
        ("E", "What is a view? Why did you use views?",
         "A saved query that behaves like a table. I used views so that the feature calculation lives in the database in one place, and the same query is used for training and for prediction."),
        ("M", "What is the difference between a table and a view?",
         "A table stores data. A view stores only the query and shows the current result every time it is used, so it never gets out of date."),
        ("M", "Which joins did you use?",
         "Inner joins in the report views, and a <b>left join</b> in <code>v_ml_dataset</code>. The left join keeps every pair from the features view, including the ongoing ones that have no final result yet; those get a NULL label."),
        ("M", "What is the difference between WHERE and HAVING?",
         "WHERE filters rows before grouping; HAVING filters groups after. I use HAVING <code>COUNT(*) = midterm_class</code> to keep only student-course pairs that have all their classes recorded."),
        ("M", "What does SUM(CASE WHEN status = 'P' THEN 1 ELSE 0 END) do?",
         "It counts the present marks. CASE gives 1 for a present row and 0 for an absent one, and SUM adds them. Divided by <code>COUNT(*)</code> and multiplied by 100 it gives the attendance percentage."),
        ("T", "What is an analytic (window) function? Where did you use one?",
         "A function that calculates over a group of rows but keeps every row. <code>AVG(pct_last8) OVER (PARTITION BY student_id)</code> gives each student's average recent attendance across all courses, and each row still stays separate. With GROUP BY I would have lost the rows."),
        ("E", "What is DUAL?",
         "A one-row system table in Oracle, used when a query needs no real table, for example <code>SELECT get_attendance_pct(2001, 1) FROM dual</code>."),
        ("M", "Did you use indexes?",
         "Only the ones Oracle creates automatically for primary keys. With about 14,000 rows nothing more is needed. For a large college I would add an index on <code>attendance(course_id, class_no)</code> to speed up the feature views."),
        ("M", "What is a transaction? Where do you use COMMIT and ROLLBACK?",
         "A group of changes that must succeed or fail together. <code>generate_risk_report</code> commits once at the end, and rolls everything back if an error occurs, so the report is never half written."),
    ]))

    # ---------------------------------------------------------------- C
    body.append(block("C", "PL/SQL objects", "The function, trigger, cursor, MERGE and exception handling. Know these line by line.", [
        ("E", "What is PL/SQL?",
         "Oracle's procedural language. It adds variables, IF and loops to SQL, and lets me store code in the database as functions, procedures and triggers."),
        ("E", "What is the difference between a function and a procedure?",
         "A function must return a value and can be used inside a SQL query. A procedure does not have to return anything and is used to perform an action. Mine: <code>get_attendance_pct</code> is a function; <code>generate_risk_report</code> is a procedure."),
        ("M", "Explain get_attendance_pct.",
         "It takes a student and a course. One query counts all rows and the present rows (<code>SELECT ... INTO</code>). If there are no rows it returns NULL, otherwise it returns <code>ROUND(100 * present / total, 2)</code>.",
         "Returning NULL for no rows avoids a division by zero and tells the caller there is nothing to report."),
        ("E", "What is a trigger?",
         "Code that Oracle runs automatically when something happens to a table, such as an INSERT or UPDATE."),
        ("M", "Explain your trigger.",
         "<code>trg_attendance_date</code> is a BEFORE INSERT OR UPDATE row-level trigger on <code>ATTENDANCE</code>. If <code>:NEW.class_date</code> is later than today, it raises error ORA-20001 and the row is rejected."),
        ("T", "Why a trigger and not a CHECK constraint?",
         "A CHECK constraint cannot call <code>SYSDATE</code>, because its answer would change over time. A comparison with today's date therefore needs a trigger."),
        ("M", "BEFORE and AFTER triggers, row-level and statement-level: what is the difference?",
         "BEFORE runs before the change reaches the table, so it can stop it; AFTER runs afterwards. Row-level (<code>FOR EACH ROW</code>) runs once per row and can use <code>:NEW</code> and <code>:OLD</code>; statement-level runs once per statement. Mine is BEFORE and row-level, because I want to reject a bad row."),
        ("M", "What is a cursor? Explicit or implicit?",
         "A pointer to the result of a query, used to read rows one by one. <code>SELECT ... INTO</code> in the function uses an implicit cursor. In the procedure I declared an explicit cursor <code>c_pred</code> and read it with a FOR loop, which opens, fetches and closes it automatically."),
        ("T", "What is MERGE and why did you use it?",
         "MERGE updates a row if it exists and inserts it if it does not (an &ldquo;upsert&rdquo;). It makes <code>generate_risk_report</code> safe to run again: the old report row is updated instead of causing a duplicate-key error."),
        ("M", "How does your exception handling work?",
         "The EXCEPTION block catches any error (<code>WHEN OTHERS</code>), rolls back the changes, prints the error message with <code>SQLERRM</code>, and then re-raises the error with <code>RAISE</code> so that the caller also knows it failed."),
        ("E", "What does RAISE_APPLICATION_ERROR do?",
         "It stops the statement with an error number and message that I choose. User error numbers must be between -20000 and -20999. I use -20001."),
        ("E", "What are SET SERVEROUTPUT ON and DBMS_OUTPUT?",
         "<code>DBMS_OUTPUT.PUT_LINE</code> prints a message from PL/SQL. <code>SET SERVEROUTPUT ON</code> tells SQL*Plus to display it."),
        ("E", "Why is there a / after the PL/SQL blocks?",
         "In SQL*Plus a PL/SQL block ends with <code>/</code> on its own line, which tells Oracle to run it. A semicolon alone would end only one statement inside the block."),
        ("M", "What happens if generate_risk_report fails halfway?",
         "The exception handler rolls everything back, so the report table keeps its earlier content. Nothing is half written."),
    ]))

    # ---------------------------------------------------------------- D
    body.append(block("D", "Machine learning", "No maths background needed. These answers use plain language.", [
        ("E", "What is machine learning?",
         "Instead of writing the rules myself, I give the computer past examples with known outcomes, and it finds the pattern. Then it applies that pattern to new cases."),
        ("E", "What kind of problem is this?",
         "Supervised classification. &ldquo;Supervised&rdquo; because the past data has the correct answer (finished below 75% or not). &ldquo;Classification&rdquo; because the answer is one of two classes."),
        ("M", "What is logistic regression?",
         "A model for yes/no questions. It multiplies each input by a weight, adds them up into a score, and converts the score to a probability between 0 and 1 with the S-shaped sigmoid function <i>p = 1 / (1 + e<sup>&minus;z</sup>)</i>.",
         "It is called regression because it fits a weighted sum, but it is used for classification because the result is turned into a probability."),
        ("E", "What is a feature? What is a label?",
         "Features are the inputs the model looks at (my three attendance numbers). The label is the answer I want to predict (finished below 75%, yes or no)."),
        ("E", "What are your three features?",
         "<b>pct_so_far:</b> attendance over classes 1 to 24. <b>pct_last8:</b> attendance over classes 17 to 24. <b>all_courses_l8:</b> the last-8 attendance averaged across all the student's courses."),
        ("M", "How do you train and how do you predict?",
         f"Rows with a known outcome (finished terms, {len(train)} pairs) are used to train. Rows without one (the ongoing term, {len(rep)} pairs) are predicted. The database separates them automatically, because the label is NULL for ongoing pairs."),
        ("M", "What is standardisation and why did you do it?",
         "Subtract the average and divide by the spread, so that all inputs are on a similar scale. It makes the weights comparable and helps the model fit properly."),
        ("M", "What is cross-validation? Why 10-fold and stratified?",
         f"I split the {len(train)} pairs into 10 parts. Each part is predicted by a model trained on the other 9, so every prediction is made by a model that never saw that row. 10 is the usual balance between enough training data and enough tests. Stratified means each part keeps the same share of safe and at-risk students."),
        ("E", "What is accuracy?",
         f"The share of predictions that were correct. Mine is {pct(m['model_acc'], 0)}: {tn + tp} of {len(train)} pairs right."),
        ("T", "Explain your confusion matrix.",
         f"Out of {len(train)} finished pairs: {tn} safe and predicted safe, {tp} at risk and predicted at risk (the correct ones), {fp} safe but flagged (false alarms), and {fn} at risk but missed.",
         f"Precision: of the {tp + fp} flagged, {tp} really ended below 75% ({pct(tp / (tp + fp))}). Recall: of the {tp + fn} that really ended below 75%, {tp} were flagged ({pct(tp / (tp + fn))})."),
        ("M", "What is overfitting? How did you guard against it?",
         "When a model memorises the training data and then fails on new data. I used a simple model with only 3 features and checked it on data it had not seen, using cross-validation."),
        ("T", "What is data leakage? How did you avoid it?",
         "When the model is accidentally given information from the future. My features only read classes up to 24, and the label comes from a separate view that looks at all 40. I also tested this: when I reverse every mark after class 24, the features do not change."),
        ("M", "What do the model's weights tell you?",
         f"All three are negative: more attendance means less risk. Attendance so far has the biggest weight ({b1:.2f}), then recent attendance across all courses ({b3:.2f}). The last-8 figure for the same course has a small weight ({b2:.2f}), because the other two already carry most of its information."),
        ("M", "Why the risk levels 0.7 and 0.4?",
         "They are judgement cut-offs for &ldquo;likely&rdquo; and &ldquo;worth a look&rdquo;. I did not tune them. They live in the procedure, so a department can change them without retraining."),
        ("T", "Why logistic regression and not a decision tree, random forest or a neural network?",
         "The data is small (300 rows, 3 features), and I wanted a model I can explain completely and that gives a probability. A complex model would not be more accurate here and would be harder to explain. The code is a pipeline, so another model can be swapped in easily."),
        ("M", "Why is the model trained outside Oracle?",
         "scikit-learn made it simple to train and check. Oracle has its own machine-learning package, and moving the training inside the database is on my future-work list. Right now the two sides exchange a CSV file and a generated SQL script."),
        ("E", "Are your classes balanced?",
         f"Yes: exactly {int((y == 0).sum())} safe and {int((y == 1).sum())} at risk. That means accuracy is a fair measure, because guessing one class always would give only 50%."),
    ]))

    # ---------------------------------------------------------------- E
    body.append(block("E", "Results and testing", "What the numbers say, and how you know the work is correct.", [
        ("E", "How accurate is the model?",
         f"{pct(m['model_acc'], 0)} under 10-fold cross-validation, against {pct(m['rule_acc'], 0)} for the simple rule. I repeated it with folds that keep each student's three courses together, and it stayed at 88%."),
        ("T", "Only 3% better than a simple rule. Why bother?",
         f"Overall accuracy hides the main benefit. The rule can never flag a student who is above 75% at mid-term. {n_hid} such cases (a student in one course) still finished below 75%, and the model found {caught} of them ({pct(caught / n_hid, 0)}) against none for the rule. That is the part the project is for."),
        ("M", "What does the model get wrong?",
         f"It misses some cases and sometimes flags students who are fine. Among {n_safe} cases (a student in one course) that looked safe and stayed safe, {fa} ({pct(fa / n_safe, 0)}) got a false alarm. A false alarm costs one conversation, which is cheap, so I accepted that trade."),
        ("E", "Which feature matters most?",
         "Attendance so far (<code>pct_so_far</code>), then the recent attendance across all courses."),
        ("M", "What did your report show for the current term?",
         f"Out of {len(rep)} student-course pairs: {nH} HIGH, {nM} MEDIUM and {nL} LOW. {n_stu} of the 30 students have at least one flagged course. {len(early)} of the flagged pairs are early warnings."),
        ("M", "How did you test the project?",
         "Four automated checks on the real data: the features match an independent recalculation in Python; finished and ongoing terms are separated correctly; the features do not change if I alter classes after 24; and every risk level matches its probability range. In Oracle I test the trigger, CHECK constraint, foreign key, function and re-running the procedure (Chapter 9 of the report)."),
        ("M", "What error do you get if you insert a class dated in the future?",
         "ORA-20001, &lsquo;Attendance cannot be marked for a future date&rsquo;, raised by the trigger."),
        ("T", "Is 88% accuracy good?",
         "It is good for this sample, but the sample is generated, so I would not promise the same number on real data. Real attendance is noisier, and I expect a lower figure. What the project shows is that the method works end to end."),
    ]))

    # ---------------------------------------------------------------- F
    body.append(block("F", "Tough questions", "The ones that make people nervous. The answers are simple and honest, and honest answers score well.", [
        ("T", "Is your data real?",
         "No. I generated it with a program (<code>generate_data.py</code>) with a fixed random seed, because real student attendance is private data. I built in the pattern that some students slip during the term, so the accuracy describes my sample, not a real college. If a college gave me real data, it would load into the same tables and the same views and scripts would run unchanged."),
        ("T", "Then isn't your accuracy meaningless?",
         "It is not a claim about real students, but it still proves that the pipeline works: the features are computed correctly, there is no leakage, and the model beats the rule on the students the rule cannot see. The numbers would change with real data, and I say so in the limitations."),
        ("T", "Does your PL/SQL run on your website?",
         "No. Oracle cannot run on a normal web host, so the website uses SQLite with the same tables and the same views (copied from my Oracle file). The function, trigger and procedure are shown there as source. The submitted project is the Oracle scripts; the website is a demonstration."),
        ("T", "What if a student was absent with permission, such as medical leave?",
         "My status column only has P and A, so that is a limitation. A real system would add a third status for excused absence, and I would decide whether it counts towards the percentage."),
        ("T", "Is it fair to predict about students? What about privacy?",
         "The output should be used to offer help, not to punish, and the model uses only attendance numbers. I did not use real people's data. In real use the data should be anonymised or access-controlled, and the results checked for any group being flagged unfairly."),
        ("M", "What happens when a new term starts?",
         "Load the new attendance, wait until class 24, export the dataset, run the Python script, and run the generated SQL file. The finished terms become extra training data for the next run, so the model keeps learning."),
        ("T", "How would this work for 10,000 students?",
         "Scoring is cheap, because it is one pass over the data. The main work is in the views, which would need indexes on the attendance table and, for very large data, partitioning by course or term. I have not tested it at that size."),
        ("T", "Who is allowed to run the procedure? What about security?",
         "I have not set up roles. In a real deployment I would give the attendance staff the right to insert attendance, and only a few users the right to execute <code>generate_risk_report</code> and see the risk report."),
        ("M", "What are the limitations of your project?",
         "Generated data; only one prediction point (class 24); only attendance, no marks; the model is trained outside the database; the risk levels were not tuned; <code>class_date</code> is repeated on every attendance row; and the website does not run the PL/SQL itself."),
        ("M", "How could you improve it?",
         "Use real data and test on a later term; predict every week instead of once; train inside Oracle; schedule the report with DBMS_SCHEDULER and email the HIGH list to mentors; and add the <code>CLASS_SESSION</code> table."),
        ("T", "Can the model be wrong about a student?",
         "Yes. It gives a probability, not a certainty. A 90% risk still means about one in ten such students recover. That is why it is called a warning and not a decision."),
        ("M", "Why only three features?",
         "Attendance is all the database holds for this project, and three well-chosen features were enough to beat the simple rule. More features, such as marks or leave records, are possible later."),
    ]))

    # ---------------------------------------------------------------- G
    body.append(block("G", "The demo and the website", "What to click, what to say, and the queries you may be asked to write.", [
        ("E", "What does your website show?",
         "The key numbers; a table of at-risk students you can filter and search; a squares view of one student's attendance; sliders that run the model; a SQL console on the real data; and the Oracle source code."),
        ("M", "How does SQL run in a browser with no server?",
         "The page loads <b>sql.js</b>, which is SQLite compiled to WebAssembly, and a database file with my tables and views. Queries run on the visitor's own computer."),
        ("M", "How does the website run the model?",
         "The fitted weights are saved in a small JSON file. The page applies the same equation (standardise, weighted sum, sigmoid) in JavaScript, so it gives the same probability as Python."),
        ("M", "How is the site built, and how can you be sure it matches the report?",
         "<code>build_site.py</code> creates the database from the same data and the views in <code>03_plsql.sql</code>, runs the real <code>predict_risk.py</code>, and checks that it gets 300 training pairs, 50 flagged and 11 early warnings. If any number differs, the build stops."),
    ]))
    body[-1] = body[-1].replace("</section>", f"""
<h2>A three-minute demo script</h2>
<ol>
<li><b>Oracle:</b> run the scripts in the order in Appendix A of the report. Show <code>SELECT * FROM v_at_risk_students ORDER BY risk_prob DESC;</code></li>
<li><b>Website:</b> open the link. Point to the five tiles: 300 pairs, 88% against 85%, 50 flagged, 11 early warnings.</li>
<li>Click <b>Early warning</b>. Pick a student at exactly 75% and click the row: the squares show the red absences creeping in.</li>
<li>Move the three sliders until the risk goes from LOW to HIGH. This shows how the model reacts.</li>
<li>In the SQL console, run the query for early warnings, then show the Oracle source tab for <code>generate_risk_report</code>.</li>
</ol>

<h2>Queries you might be asked to write</h2>
<p class="muted">All of these work in Oracle and in the website's SQL console.</p>
<div class="cap">1. Attendance percentage of every student in course 1, lowest first</div>
{sql('''SELECT student_id,
       ROUND(100 * SUM(CASE WHEN status = 'P' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct
  FROM attendance
 WHERE course_id = 1
 GROUP BY student_id
 ORDER BY pct;''')}
<div class="cap">2. HIGH risk students, most likely first</div>
{sql("SELECT * FROM v_at_risk_students WHERE risk_level = 'HIGH' ORDER BY risk_prob DESC;")}
<div class="cap">3. Number of flagged students in each department</div>
{sql('''SELECT s.department, COUNT(DISTINCT r.student_id) AS students
  FROM risk_report r
  JOIN student s ON s.student_id = r.student_id
 WHERE r.risk_level IN ('HIGH', 'MEDIUM')
 GROUP BY s.department;''')}
<div class="cap">4. Students flagged in more than one course</div>
{sql('''SELECT student_id, COUNT(*) AS flagged_courses
  FROM risk_report
 WHERE risk_level <> 'LOW'
 GROUP BY student_id
HAVING COUNT(*) > 1;''')}
<div class="cap">5. The classes one student missed</div>
{sql("SELECT class_no, class_date FROM attendance\n WHERE student_id = 2001 AND course_id = 1 AND status = 'A'\n ORDER BY class_no;")}
</section>""")

    # ---------------------------------------------------------------- H
    gloss = [("Primary key", "Column(s) that identify a row uniquely; never NULL"), ("Foreign key", "Column that must match a primary key in another table"),
             ("Constraint", "A rule the database enforces on the data"), ("Normalisation", "Organising tables to remove repeated and dependent data"),
             ("View", "A saved query that behaves like a table"), ("Trigger", "Code that runs automatically when a table changes"),
             ("Function", "Stored code that returns a value and can be used in a query"), ("Procedure", "Stored code that performs an action"),
             ("Cursor", "A pointer used to read query results row by row"), ("MERGE", "Update if the row exists, insert if it does not"),
             ("Feature", "An input the model looks at"), ("Label", "The answer the model learns to predict"),
             ("Training", "Letting the model learn from rows with known answers"), ("Cross-validation", "Testing on parts of the data the model has not seen, in turn"),
             ("Accuracy", "Share of predictions that were correct"), ("Precision", "Of the cases flagged, how many were truly at risk"),
             ("Recall", "Of the cases truly at risk, how many were flagged"), ("Overfitting", "Memorising the training data instead of learning the pattern"),
             ("Data leakage", "Giving the model information from the future"), ("Threshold", "The cut-off that turns a probability into a level")]
    toc.append((1, "H", "Quick reference", "Quick reference"))
    body.append(f"""
<section class="chapter opener"><div class="big">H</div><div class="slabel">SECTION H</div><h1>Quick reference</h1>
<p class="intro">One page of terms, and what to do when your mind goes blank.</p>
<h2>Terms in one line</h2>
{tbl2(gloss)}
<h2>If your mind goes blank</h2>
<ul>
<li>Take a breath and repeat the question slowly. It gives you time.</li>
<li>Go back to the flow: <b>store, extract, predict, report</b>. Almost every question fits one of those four steps.</li>
<li>Say what you do know: &ldquo;I did not use that, but in my project the closest thing is ...&rdquo;.</li>
<li>If you are asked to explain a line of code, read it out loud word by word and say what each part does. The code is short.</li>
</ul></section>""")

    # ---------------------------------------------------------------- front pages and assembly
    def toc_html():
        rows = []
        for lvl, letter, title, key in toc:
            pg = pages.get(key, "")
            tag = f"<span class='tn'>{letter}</span>" if letter else "<span class='tn'></span>"
            rows.append(f"<div class='tr'><span class='tt'>{tag}{title}</span><span class='dots'></span><span class='tp'>{pg}</span></div>")
        return '<section class="chapter"><h1 class="plain">Contents</h1><div class="toc">' + "".join(rows) + "</div></section>"

    cover = f"""
<section class="cover"><div class="band"></div><div class="inner">
 <div class="inst">Institute of Engineering and Management<br><span>Kolkata</span></div>
 <div class="kind">DBMS Lab &nbsp;&middot;&nbsp; PCCCS591</div>
 <h1 class="ctitle">Viva Preparation Guide</h1>
 <p class="csub">Questions and answers for the project<br><b>{TITLE}</b></p>
 <div class="who">{NAME}</div>
 <table class="id"><tr><td>Roll No.</td><td>{ROLL}</td></tr><tr><td>Enrollment No.</td><td>{ENROLL}</td></tr>
 <tr><td>Programme</td><td>B.Tech CSE (IoT, CS, BT)</td></tr><tr><td>Year / Semester</td><td>3rd Year, Semester 5</td></tr></table>
</div></section>"""

    css = base_css("Viva Guide  |  Attendance Risk Prediction System", "Calibri, 'Segoe UI', sans-serif", "Georgia, serif") + f"""
body {{ font-size: 10.8pt; line-height: 1.5; text-align: left; hyphens: manual; }}
.chapter {{ break-before: page; }}
h1 {{ font-size: 26pt; margin: 0 0 4mm; padding-bottom: 3mm; border-bottom: 1.2pt solid {NAVY}; }} h1.plain {{ margin-top: 8mm; }}
h2 {{ font-size: 14pt; margin: 5.5mm 0 2mm; }}
.muted {{ color: {MUTED}; }} .lead {{ font-size: 11.5pt; }}
ul, ol {{ margin: 0 0 3mm; padding-left: 6mm; }} li {{ margin-bottom: 1.6mm; }}
.tag, .lvl {{ font: 700 8pt Calibri, sans-serif; letter-spacing: .1em; text-transform: uppercase; padding: .4mm 2mm; border-radius: 1mm; color: #fff; }}
.tag.easy, .q.easy .lvl {{ background: {BLUE}; }} .tag.med, .q.med .lvl {{ background: {NAVY}; }} .tag.hard, .q.hard .lvl {{ background: {ACCENT}; }}
.pitch {{ border-left: 3pt solid {NAVY}; background: #f3f5f8; padding: 3mm 5mm; margin: 2mm 0 3mm; font-family: Georgia, serif; font-size: 10.3pt; line-height: 1.5; }}
.opener .big {{ font: 700 90pt/1 Georgia, serif; color: #e6e9ee; position: absolute; right: 0; top: -12mm; }}
.opener {{ position: relative; }} .slabel {{ font: 700 9.5pt Calibri, sans-serif; letter-spacing: .24em; color: {MUTED}; margin-top: 6mm; }}
.intro {{ color: {MUTED}; font-size: 11.5pt; margin: 0 0 6mm; max-width: 130mm; }}
.q {{ border-left: 3pt solid {BLUE}; padding: .8mm 0 .8mm 4.5mm; margin: 0 0 4mm; break-inside: avoid; }}
.q.med {{ border-color: {NAVY}; }} .q.hard {{ border-color: {ACCENT}; }}
.qh {{ display: flex; align-items: center; gap: 2.5mm; margin-bottom: 1mm; }}
.qn {{ font: 700 9.5pt Calibri, sans-serif; color: {MUTED}; letter-spacing: .06em; }}
.qt {{ font: bold 11.8pt/1.35 Georgia, serif; color: {INK}; margin-bottom: 1.5mm; }}
.ans p {{ margin: 0 0 1.5mm; }} .ans ol, .ans ul {{ margin: 0 0 1mm; }}
.more {{ margin-top: 2mm; font-size: 10pt; color: #3b4452; background: #f6f7f9; padding: 1.5mm 3mm; border-radius: 1mm; }}
table.kv td:first-child {{ width: 26%; font-weight: bold; color: {NAVY}; }} table.kv th {{ display: none; }}
table.kv {{ font-size: 10pt; }} table.kv {{ border-top: 1.2pt solid {INK}; }}
.toc {{ margin-top: 6mm; }} .tr {{ display: flex; align-items: baseline; font-size: 12pt; padding: 2mm 0; }}
.tn {{ display: inline-block; min-width: 9mm; font-weight: bold; color: {NAVY}; }} .dots {{ flex: 1; border-bottom: 1pt dotted #9aa3af; margin: 0 2mm; transform: translateY(-1mm); }} .tp {{ min-width: 6mm; text-align: right; font-weight: bold; }}
.cover {{ height: 296mm; width: 210mm; position: relative; break-after: page; padding: 0; }}
.band {{ position: absolute; left: 0; top: 0; bottom: 0; width: 22mm; background: {NAVY}; }}
.inner {{ position: absolute; left: 42mm; right: 22mm; top: 46mm; }}
.inst {{ font: 600 12pt Georgia, serif; letter-spacing: .08em; text-transform: uppercase; color: {NAVY}; }}
.inst span {{ font: 11pt Georgia, serif; letter-spacing: .5em; color: {MUTED}; }}
.kind {{ font: 700 10pt Calibri, sans-serif; letter-spacing: .24em; text-transform: uppercase; color: {MUTED}; margin-top: 3mm; }}
.ctitle {{ font: bold 40pt/1.1 Georgia, serif; color: {INK}; border: 0; margin: 40mm 0 8mm; padding: 0; }}
.csub {{ font: 13pt/1.6 Georgia, serif; color: {MUTED}; margin: 0 0 40mm; }} .csub b {{ color: {INK}; }}
.who {{ font: bold 22pt Georgia, serif; color: {NAVY}; margin-bottom: 5mm; }}
table.id {{ width: 95mm; font-size: 10.5pt; border-top: .8pt solid {NAVY}; border-bottom: .8pt solid {NAVY}; margin: 0; }}
table.id td {{ border-bottom: .4pt solid {GRID}; padding: 1.6mm 1mm; }} table.id tr:last-child td {{ border-bottom: 0; }} table.id td:first-child {{ color: {MUTED}; width: 36%; }} table.id td:last-child {{ font-weight: bold; }}
"""
    html_doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Viva Preparation Guide: {TITLE}</title><style>{css}</style></head><body>'
                + cover + toc_html() + "".join(body) + "</body></html>")
    return html_doc, toc


def tbl2(rows):
    return ('<table class="kv"><thead><tr><th>Item</th><th>Detail</th></tr></thead><tbody>'
            + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</tbody></table>")
