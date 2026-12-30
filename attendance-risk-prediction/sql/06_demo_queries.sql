-- ============================================================
-- AI-Based Student Attendance Risk Prediction System
-- DBMS Lab (PCCCS591)
-- Author : Shraddha Pandey
-- File   : 06_demo_queries.sql  (queries to show in the viva)
-- ============================================================

-- 1. Highest-risk students first
SELECT * FROM v_at_risk_students ORDER BY risk_prob DESC;

-- 2. How many pairs fall in each risk level
SELECT risk_level, COUNT(*) AS pairs FROM risk_report GROUP BY risk_level ORDER BY pairs DESC;

-- 3. Early warnings: still >= 75% today, but the model expects a drop
SELECT student_name, course_name, attendance_pct, risk_prob
  FROM v_at_risk_students
 WHERE alert_type = 'EARLY WARNING'
 ORDER BY risk_prob DESC;

-- 4. Attendance % of one student using the function
SELECT get_attendance_pct(2001, 1) AS pct FROM dual;

-- 5. Trigger check: this insert must FAIL with ORA-20001
-- INSERT INTO attendance VALUES (2001, 1, 99, SYSDATE + 5, 'P');
