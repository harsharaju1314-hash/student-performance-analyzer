"""
generate_data.py
Generates a realistic synthetic student-performance dataset and saves it to data/students.csv
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 1000

study_hours      = np.clip(np.random.normal(5, 2.5, N), 0, 14)
attendance_pct   = np.clip(np.random.normal(75, 15, N), 20, 100)
prev_gpa         = np.clip(np.random.normal(6.5, 1.5, N), 2, 10)
sleep_hours      = np.clip(np.random.normal(6.5, 1.2, N), 3, 10)
assignments_done = np.clip(np.random.normal(75, 20, N), 0, 100)
stress_level     = np.clip(np.random.normal(5, 2, N), 1, 10)
internet_hours   = np.clip(np.random.normal(3, 1.5, N), 0, 10)
part_time_job    = np.random.choice([0, 1], N, p=[0.65, 0.35])
tutoring         = np.random.choice([0, 1], N, p=[0.70, 0.30])
gender           = np.random.choice(['Male', 'Female', 'Other'], N, p=[0.48, 0.48, 0.04])
department       = np.random.choice(
    ['Computer Science', 'Engineering', 'Business', 'Sciences', 'Arts'], N,
    p=[0.25, 0.25, 0.20, 0.20, 0.10])
scholarship      = np.random.choice([0, 1], N, p=[0.60, 0.40])

score = (
    study_hours      * 2.5 +
    attendance_pct   * 0.25 +
    prev_gpa         * 3.0 +
    sleep_hours      * 1.0 +
    assignments_done * 0.15 +
    tutoring         * 5.0 +
    scholarship      * 3.0 -
    stress_level     * 1.5 -
    internet_hours   * 1.0 -
    part_time_job    * 3.0 +
    np.random.normal(0, 5, N)
)

score_min, score_max = score.min(), score.max()
final_grade = ((score - score_min) / (score_max - score_min) * 58 + 40).round(1)
final_grade = np.clip(final_grade, 40, 98)

def grade_letter(g):
    if g >= 90: return 'O'
    if g >= 80: return 'A+'
    if g >= 70: return 'A'
    if g >= 60: return 'B+'
    if g >= 50: return 'B'
    return 'C'

pass_fail = (final_grade >= 50).astype(int)

df = pd.DataFrame({
    'student_id':        [f'STU{str(i).zfill(4)}' for i in range(1, N+1)],
    'gender':            gender,
    'department':        department,
    'study_hours_day':   study_hours.round(1),
    'attendance_pct':    attendance_pct.round(1),
    'prev_gpa':          prev_gpa.round(2),
    'sleep_hours':       sleep_hours.round(1),
    'assignments_done':  assignments_done.round(1),
    'stress_level':      stress_level.round(1),
    'internet_hours_day':internet_hours.round(1),
    'part_time_job':     part_time_job,
    'tutoring':          tutoring,
    'scholarship':       scholarship,
    'final_grade':       final_grade,
    'grade_letter':      [grade_letter(g) for g in final_grade],
    'pass_fail':         pass_fail,
})

import os; os.makedirs('data', exist_ok=True); df.to_csv('data/students.csv', index=False)
print(f"Dataset saved — {N} students, {df.shape[1]} features")
print(df.head())
