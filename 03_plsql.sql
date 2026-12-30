-- ============================================================
-- AI-Based Student Attendance Risk Prediction System
-- DBMS Lab (PCCCS591)
-- Author : Shraddha Pandey
-- File   : 03_plsql.sql  (function, views, trigger, procedure)
-- ============================================================
SET SERVEROUTPUT ON

-- ---------- FUNCTION: attendance % of one student in one course ----------
CREATE OR REPLACE FUNCTION get_attendance_pct (
  p_student_id NUMBER,
  p_course_id  NUMBER
) RETURN NUMBER IS
  v_total   NUMBER;
  v_present NUMBER;
BEGIN
  SELECT COUNT(*), NVL(SUM(CASE WHEN status = 'P' THEN 1 ELSE 0 END), 0)
    INTO v_total, v_present
    FROM attendance
   WHERE student_id = p_student_id
     AND course_id  = p_course_id;

  IF v_total = 0 THEN
    RETURN NULL;
  END IF;
  RETURN ROUND(100 * v_present / v_total, 2);
END;
/

-- ---------- TRIGGER: no attendance for a future date ----------
CREATE OR REPLACE TRIGGER trg_attendance_date
BEFORE INSERT OR UPDATE ON attendance
FOR EACH ROW
BEGIN
  IF :NEW.class_date > TRUNC(SYSDATE) THEN
    RAISE_APPLICATION_ERROR(-20001, 'Attendance cannot be marked for a future date');
  END IF;
END;
/

-- ---------- VIEW: features seen at mid-term (the model's input) ----------
-- pct_so_far     : attendance % over the classes up to the mid-term point
-- pct_last8      : attendance % over the 8 classes just before mid-term (recent trend)
-- all_courses_l8 : the same recent % averaged over ALL of the student's courses
--                  (a student who is slipping usually slips in every subject)
CREATE OR REPLACE VIEW v_student_features AS
SELECT x.student_id,
       x.course_id,
       x.pct_so_far,
       x.pct_last8,
       ROUND(AVG(x.pct_last8) OVER (PARTITION BY x.student_id), 2) AS all_courses_l8
  FROM (SELECT a.student_id,
               a.course_id,
               ROUND(100 * SUM(CASE WHEN a.status = 'P' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_so_far,
               ROUND(100 * SUM(CASE WHEN a.class_no > c.midterm_class - 8 AND a.status = 'P' THEN 1 ELSE 0 END)
                         / COUNT(CASE WHEN a.class_no > c.midterm_class - 8 THEN 1 END), 2) AS pct_last8
          FROM attendance a
          JOIN course c ON c.course_id = a.course_id
         WHERE a.class_no <= c.midterm_class
         GROUP BY a.student_id, a.course_id, c.midterm_class
        HAVING COUNT(*) = c.midterm_class) x;

-- ---------- VIEW: end-of-term result (only for terms that are fully recorded) ----------
CREATE OR REPLACE VIEW v_final_result AS
SELECT a.student_id,
       a.course_id,
       ROUND(100 * SUM(CASE WHEN a.status = 'P' THEN 1 ELSE 0 END) / COUNT(*), 2) AS final_pct
  FROM attendance a
  JOIN course c ON c.course_id = a.course_id
 GROUP BY a.student_id, a.course_id, c.total_classes
HAVING COUNT(*) = c.total_classes;

-- ---------- VIEW: dataset exported to Python ----------
-- final_label = 1 if the student ended the term below 75%, 0 if not,
-- and NULL if the term is still running (these are the rows we predict).
CREATE OR REPLACE VIEW v_ml_dataset AS
SELECT f.student_id,
       f.course_id,
       f.pct_so_far,
       f.pct_last8,
       f.all_courses_l8,
       CASE WHEN r.final_pct IS NULL THEN NULL
            WHEN r.final_pct < 75   THEN 1
            ELSE 0 END AS final_label
  FROM v_student_features f
  LEFT JOIN v_final_result r
         ON r.student_id = f.student_id AND r.course_id = f.course_id;

-- ---------- PROCEDURE: turn model output into the risk report ----------
CREATE OR REPLACE PROCEDURE generate_risk_report IS
  CURSOR c_pred IS
    SELECT student_id, course_id, risk_prob FROM ml_prediction;
  v_pct   NUMBER;
  v_level VARCHAR2(6);
  v_count NUMBER := 0;
BEGIN
  FOR r IN c_pred LOOP
    v_pct := get_attendance_pct(r.student_id, r.course_id);

    IF r.risk_prob >= 0.7 THEN
      v_level := 'HIGH';
    ELSIF r.risk_prob >= 0.4 THEN
      v_level := 'MEDIUM';
    ELSE
      v_level := 'LOW';
    END IF;

    MERGE INTO risk_report t
    USING (SELECT r.student_id AS sid, r.course_id AS cid FROM dual) s
       ON (t.student_id = s.sid AND t.course_id = s.cid)
    WHEN MATCHED THEN
      UPDATE SET t.attendance_pct = v_pct,
                 t.risk_prob      = r.risk_prob,
                 t.risk_level     = v_level,
                 t.generated_on   = SYSDATE
    WHEN NOT MATCHED THEN
      INSERT (student_id, course_id, attendance_pct, risk_prob, risk_level, generated_on)
      VALUES (r.student_id, r.course_id, v_pct, r.risk_prob, v_level, SYSDATE);

    v_count := v_count + 1;
  END LOOP;

  COMMIT;
  DBMS_OUTPUT.PUT_LINE('Risk report generated for ' || v_count || ' student-course pairs.');
EXCEPTION
  WHEN OTHERS THEN
    ROLLBACK;
    DBMS_OUTPUT.PUT_LINE('Report generation failed: ' || SQLERRM);
    RAISE;
END;
/

-- ---------- VIEW: students who need attention ----------
-- EARLY WARNING = still at/above 75% today, but the model expects them to fall below.
CREATE OR REPLACE VIEW v_at_risk_students AS
SELECT s.student_id,
       s.student_name,
       c.course_name,
       r.attendance_pct,
       r.risk_prob,
       r.risk_level,
       CASE WHEN r.attendance_pct >= 75 THEN 'EARLY WARNING'
            ELSE 'ALREADY BELOW 75' END AS alert_type
  FROM risk_report r
  JOIN student s ON s.student_id = r.student_id
  JOIN course  c ON c.course_id  = r.course_id
 WHERE r.risk_level IN ('HIGH', 'MEDIUM');
