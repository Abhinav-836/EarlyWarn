"""
Synthetic data generator for the Academic Early Warning app.

Structure is modelled on open student datasets (UCI "Student Performance",
Open University "OULAD" - studentInfo / studentAssessment / attendance-style logs)
so real CSVs with the same columns can be dropped into ./data later.

Creates:
  data/students.csv    student_id, branch, semester, section, prev_sgpa
  data/attendance.csv  student_id, subject, week, present (1/0)
  data/progress.csv    student_id, subject, week, type (assignment|quiz|lab|internal), submitted, late, score, max_score

Personas are mixed in on purpose so every rule can be demonstrated:
  steady, declining attendance, missed-assignment streak, quiz drop,
  lab gaps, multi-issue, attendance-only dip, low-data (new / transfer) students.
"""
import os
import random

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

BRANCHES = {"CSE": ["DSA", "DBMS", "OS", "CN"], "ECE": ["Signals", "VLSI", "Microprocessors", "CN"],
            "ME": ["Thermodynamics", "Fluid Mechanics", "Machine Design", "Manufacturing"]}
WEEKS = 10
PERSONAS = (["steady"] * 52 + ["declining_attendance"] * 8 + ["missed_assignments"] * 7 + ["quiz_drop"] * 7 +
            ["lab_gaps"] * 5 + ["multi_issue"] * 8 + ["attendance_only"] * 5 + ["low_data"] * 8)


def clip(x, lo=0.0, hi=1.0):
    return float(max(lo, min(hi, x)))


def main(out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    students, att, prog = [], [], []
    random.shuffle(PERSONAS)

    for i, persona in enumerate(PERSONAS, start=1):
        sid = f"S{i:03d}"
        branch = random.choice(list(BRANCHES))
        sem = random.choice([3, 5])
        students.append({"student_id": sid, "branch": branch, "semester": sem,
                         "section": random.choice("ABC"), "prev_sgpa": round(np.random.uniform(6.0, 9.5), 2)})

        base_att = np.random.uniform(0.80, 0.97)
        base_quiz = np.random.uniform(0.60, 0.92)
        weeks = range(1, WEEKS + 1)
        if persona == "low_data":
            weeks = range(WEEKS - 2, WEEKS + 1)  # joined late: only 3 weeks of records

        for subj in BRANCHES[branch]:
            for w in weeks:
                late = w > WEEKS - 4  # last 4 weeks = "recent"
                p = base_att
                if persona in ("declining_attendance", "multi_issue", "attendance_only") and late:
                    p = base_att - np.random.uniform(0.35, 0.55)
                att.append({"student_id": sid, "subject": subj, "week": w, "present": int(random.random() < clip(p))})

                if w % 2 == 0:  # assignment every 2 weeks
                    miss_p = 0.05
                    if persona in ("missed_assignments", "multi_issue") and late:
                        miss_p = 0.9
                    sub = int(random.random() > miss_p)
                    late_p = 0.08 if persona not in ("missed_assignments", "multi_issue") else 0.6
                    late_flag = int(sub and random.random() < late_p)
                    prog.append({"student_id": sid, "subject": subj, "week": w, "type": "assignment",
                                 "submitted": sub, "late": late_flag,
                                 "score": round(np.random.uniform(6, 10), 1) if sub else 0, "max_score": 10})
                if w % 3 == 0:  # quiz every 3 weeks
                    q = base_quiz + np.random.normal(0, 0.05)
                    if persona in ("quiz_drop", "multi_issue") and late:
                        q -= np.random.uniform(0.30, 0.45)
                    if persona == "quiz_drop" and subj != BRANCHES[branch][1]:
                        q += 0.25  # quiz_drop persona: decline concentrated in one subject (root-cause demo)
                    prog.append({"student_id": sid, "subject": subj, "week": w, "type": "quiz",
                                 "submitted": 1, "late": 0, "score": round(clip(q) * 20, 1), "max_score": 20})
                if w in (3, 6, 9):  # lab experiments
                    done_p = 0.95 if persona not in ("lab_gaps", "multi_issue") else 0.3
                    done = int(random.random() < done_p)
                    prog.append({"student_id": sid, "subject": subj, "week": w, "type": "lab",
                                 "submitted": done, "late": 0, "score": 10 if done else 0, "max_score": 10})
                if w == 8:  # mid-term internal
                    m = base_quiz + np.random.normal(0, 0.05)
                    if persona in ("multi_issue", "quiz_drop"):
                        m -= 0.25
                    prog.append({"student_id": sid, "subject": subj, "week": w, "type": "internal",
                                 "submitted": 1, "late": 0, "score": round(clip(m) * 30, 1), "max_score": 30})

    pd.DataFrame(students).to_csv(f"{out_dir}/students.csv", index=False)
    pd.DataFrame(att).to_csv(f"{out_dir}/attendance.csv", index=False)
    pd.DataFrame(prog).to_csv(f"{out_dir}/progress.csv", index=False)
    print(f"Generated {len(students)} students, {len(att)} attendance rows, {len(prog)} progress rows in ./{out_dir}")


if __name__ == "__main__":
    main()
