-- ============================================================
-- AI-Based Student Attendance Risk Prediction System
-- DBMS Lab (PCCCS591)
-- Author : Shraddha Pandey
-- File   : 04_export_features.sql
-- Writes the dataset view to features.csv (run from SQL*Plus).
-- In SQL Developer you can instead right-click v_ml_dataset > Export > csv.
-- ============================================================
SET HEADING OFF FEEDBACK OFF PAGESIZE 0 LINESIZE 200 TRIMSPOOL ON ECHO OFF VERIFY OFF

SPOOL features.csv
PROMPT student_id,course_id,pct_so_far,pct_last8,all_courses_l8,final_label
SELECT student_id || ',' || course_id || ',' || pct_so_far || ',' || pct_last8 || ',' || all_courses_l8 || ',' || final_label
  FROM v_ml_dataset
 ORDER BY student_id, course_id;
SPOOL OFF

SET HEADING ON FEEDBACK ON PAGESIZE 14
