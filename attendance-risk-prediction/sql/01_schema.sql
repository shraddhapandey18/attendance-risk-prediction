-- ============================================================
-- AI-Based Student Attendance Risk Prediction System
-- DBMS Lab (PCCCS591)
-- Author : Shraddha Pandey
-- File   : 01_schema.sql  (tables and constraints)
-- ============================================================
SET SERVEROUTPUT ON

-- Makes the script re-runnable: drops old tables if they exist.
BEGIN
  FOR t IN (SELECT table_name FROM user_tables
            WHERE table_name IN ('RISK_REPORT','ML_PREDICTION','ATTENDANCE','COURSE','STUDENT')) LOOP
    EXECUTE IMMEDIATE 'DROP TABLE ' || t.table_name || ' CASCADE CONSTRAINTS';
  END LOOP;
END;
/

CREATE TABLE student (
  student_id      NUMBER(6)    PRIMARY KEY,
  student_name    VARCHAR2(60) NOT NULL,
  department      VARCHAR2(10) NOT NULL,
  admission_year  NUMBER(4)    NOT NULL
);

-- total_classes  : classes in a full term
-- midterm_class  : prediction is made after this many classes
CREATE TABLE course (
  course_id      NUMBER(3)    PRIMARY KEY,
  course_name    VARCHAR2(60) NOT NULL,
  total_classes  NUMBER(3)    NOT NULL,
  midterm_class  NUMBER(3)    NOT NULL,
  CONSTRAINT chk_course_classes CHECK (midterm_class > 8 AND midterm_class < total_classes)
);

-- One row per student, per course, per class. status: P = present, A = absent
CREATE TABLE attendance (
  student_id  NUMBER(6) NOT NULL,
  course_id   NUMBER(3) NOT NULL,
  class_no    NUMBER(3) NOT NULL,
  class_date  DATE      NOT NULL,
  status      CHAR(1)   NOT NULL,
  CONSTRAINT pk_attendance    PRIMARY KEY (student_id, course_id, class_no),
  CONSTRAINT fk_att_student   FOREIGN KEY (student_id) REFERENCES student(student_id),
  CONSTRAINT fk_att_course    FOREIGN KEY (course_id)  REFERENCES course(course_id),
  CONSTRAINT chk_att_status   CHECK (status IN ('P','A'))
);

-- Probabilities produced by the Python model (loaded by 05_load_predictions.sql)
CREATE TABLE ml_prediction (
  student_id  NUMBER(6)    NOT NULL,
  course_id   NUMBER(3)    NOT NULL,
  risk_prob   NUMBER(5,4)  NOT NULL,
  CONSTRAINT pk_ml_prediction PRIMARY KEY (student_id, course_id),
  CONSTRAINT fk_mlp_student   FOREIGN KEY (student_id) REFERENCES student(student_id),
  CONSTRAINT fk_mlp_course    FOREIGN KEY (course_id)  REFERENCES course(course_id),
  CONSTRAINT chk_mlp_prob     CHECK (risk_prob BETWEEN 0 AND 1)
);

-- Final automated report, filled by procedure generate_risk_report
CREATE TABLE risk_report (
  student_id      NUMBER(6)   NOT NULL,
  course_id       NUMBER(3)   NOT NULL,
  attendance_pct  NUMBER(5,2),
  risk_prob       NUMBER(5,4) NOT NULL,
  risk_level      VARCHAR2(6) NOT NULL,
  generated_on    DATE        NOT NULL,
  CONSTRAINT pk_risk_report   PRIMARY KEY (student_id, course_id),
  CONSTRAINT fk_rr_student    FOREIGN KEY (student_id) REFERENCES student(student_id),
  CONSTRAINT fk_rr_course     FOREIGN KEY (course_id)  REFERENCES course(course_id),
  CONSTRAINT chk_rr_level     CHECK (risk_level IN ('HIGH','MEDIUM','LOW'))
);
