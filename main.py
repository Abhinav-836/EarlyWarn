"""
EarlyWarn - AI Academic Early Warning (TCS Technology Day 2026)

Run:
    python -m venv venv  &&  venv\\Scripts\\activate
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
Open http://localhost:8000      (API key: put groq_api_key=... in .env)

10 factors analysed: attendance %, attendance decline, assignment completion, submission trend (late/missed),
quiz performance, quiz trend, lab completion, internal assessment, subject-wise performance, academic consistency.

12 unique features: Academic Digital Twin (what-if), Subject Root Cause, Early Warning Timeline, Explainable AI,
Personalized Recovery Roadmap, Intervention Effectiveness Tracker, AI Academic Assistant (LLM Q&A),
Student Self-Assessment, Peer Learning Recommendation, Smart Workload Detector, Smart Alert Prioritization,
Insufficient Evidence Detection.

AI: Linear-regression trends (numpy), Isolation Forest peer comparison (scikit-learn), explainable rules,
Groq LLM (llama-3.1) for assistant + faculty note - grounded only in computed evidence, template fallback.
Principle: AI suggests support, faculty decides. No labels, no disciplinary use.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from sklearn.ensemble import IsolationForest

BASE = Path(__file__).parent
DATA = BASE / "data"

# --- .env loader (no extra package needed; key name is case-insensitive) ----
if (BASE / ".env").exists():
    for line in (BASE / ".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().upper(), v.strip().strip('"').strip("'"))
GROQ_KEY = os.getenv("GROQ_API_KEY")
GROQ_PREFERRED = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "meta-llama/llama-4-scout-17b-16e-instruct",
                  "meta-llama/llama-4-maverick-17b-128e-instruct", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
                  "moonshotai/kimi-k2-instruct", "qwen/qwen3-32b"]
GROQ_CANDIDATES: list = []
GROQ_MODEL = None          # picked automatically from the models your key can access
LLM_STATUS = {"ok": None, "model": None, "error": None}

# --- Stated assumptions ------------------------------------------------------
MIN_ATT_WEEKS = 6
MIN_ASSESSMENTS = 6
RECENT_WEEKS = 4
ALERT_POINTS = 45
ALERT_MIN_FACTORS = 2
WATCH_POINTS = 20

FACTOR_NAMES = {
    "attendance_low": "Attendance percentage", "attendance_decline": "Attendance decline",
    "assignment_completion": "Assignment completion", "submission_trend": "Assignment submission trend",
    "quiz_low": "Quiz performance", "quiz_decline": "Quiz performance trend",
    "lab_incomplete": "Laboratory completion", "internal_low": "Internal assessment",
    "subject_weak": "Subject-wise performance", "inconsistent": "Academic consistency",
    "peer_outlier": "Unusual vs peers (ML)",
}
ACTIONS = {
    "attendance_low": "Mentor check-in to understand reasons for absence (health, travel, personal).",
    "attendance_decline": "Early conversation this week - the recent drop is the most actionable signal.",
    "assignment_completion": "Set up a weekly submission check with the subject teacher.",
    "submission_trend": "Discuss time management; offer one deadline extension to break the missed streak.",
    "quiz_low": "Recommend doubt-clearing sessions and practice quizzes.",
    "quiz_decline": "Peer tutoring / doubt-clearing session for the weakest subject.",
    "lab_incomplete": "Offer a lab make-up slot for pending experiments.",
    "internal_low": "Remedial session before end-semester; share practice material.",
    "subject_weak": "Involve the subject teacher of the weakest subject directly.",
    "inconsistent": "Review which assessment types go wrong - may be exam anxiety or topic gaps.",
    "peer_outlier": "Overall pattern differs from classmates - review full profile before acting.",
}

app = FastAPI(title="EarlyWarn API", version="2.0")
STATE: dict = {}
REVIEWS: dict = {}        # sid -> {decision, comment, at, baseline}
SELF_REPORTS: dict = {}   # sid -> [{category, text, at}]


# ---------------------------------------------------------------------------
def load():
    if not (DATA / "students.csv").exists():
        import generate_data
        generate_data.main(str(DATA))
    s = pd.read_csv(DATA / "students.csv")
    a = pd.read_csv(DATA / "attendance.csv")
    p = pd.read_csv(DATA / "progress.csv")
    if "late" not in p.columns:
        p["late"] = 0
    p["pct"] = np.where(p["max_score"] > 0, p["score"] / p["max_score"], np.nan)
    return s, a, p


def slope(y):
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    return float(np.polyfit(np.arange(len(y)), y, 1)[0]) if len(y) >= 3 else 0.0


def max_streak(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def nan(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def features_for(sid, a, p, upto=None):
    sa, sp = a[a.student_id == sid], p[p.student_id == sid]
    if upto is not None:
        sa, sp = sa[sa.week <= upto], sp[sp.week <= upto]
    weekly = sa.groupby("week")["present"].mean().sort_index()
    last_w = int(weekly.index.max()) if len(weekly) else 0
    recent = weekly[weekly.index > last_w - RECENT_WEEKS]
    earlier = weekly[weekly.index <= last_w - RECENT_WEEKS]

    asg = sp[sp.type == "assignment"].sort_values("week")
    quiz = sp[sp.type == "quiz"].groupby("week")["pct"].mean().sort_index()
    q_recent = quiz[quiz.index > last_w - RECENT_WEEKS]
    q_earlier = quiz[quiz.index <= last_w - RECENT_WEEKS]
    lab, internal = sp[sp.type == "lab"], sp[sp.type == "internal"]

    streak, streak_subj = 0, None
    for subj, g in asg[asg.week > last_w - RECENT_WEEKS - 2].groupby("subject"):  # repeated *recently*
        bad = ((g.sort_values("week")["submitted"] == 0) | (g.sort_values("week")["late"] == 1)).tolist()
        s_ = max_streak(bad)
        if s_ > streak:
            streak, streak_subj = s_, subj
    asg_recent = asg[asg.week > last_w - RECENT_WEEKS]
    asg_win = asg[asg.week > last_w - 8]  # completion judged on the last 8 weeks

    # subject-wise performance (factor 9)
    subjects = []
    for subj in sorted(set(sa.subject) | set(sp.subject)):
        ss_a, ss_p = sa[sa.subject == subj], sp[sp.subject == subj]
        sq = ss_p[ss_p.type == "quiz"]["pct"]
        sas = ss_p[ss_p.type == "assignment"]
        att = float(ss_a.present.mean()) if len(ss_a) else np.nan
        qz = float(sq.mean()) if len(sq) else np.nan
        sub = float(sas.submitted.mean()) if len(sas) else np.nan
        parts = [v for v in (att, qz, sub) if not nan(v)]
        subjects.append({"subject": subj, "attendance": att, "quiz": qz, "submission": sub,
                         "health": float(np.mean(parts)) if parts else np.nan})
    subjects.sort(key=lambda x: (x["health"] if not nan(x["health"]) else 9))

    graded = sp[sp.type.isin(["quiz", "internal"])]["pct"].dropna()
    return {
        "last_week": last_w,
        "att_weeks": int(len(weekly)),
        "assess_count": int(len(sp)),
        "att_overall": float(weekly.mean()) if len(weekly) else np.nan,
        "att_recent": float(recent.mean()) if len(recent) else np.nan,
        "att_earlier": float(earlier.mean()) if len(earlier) else np.nan,
        "att_slope": slope(weekly.values),
        "asg_total": int(len(asg)),
        "asg_completed": int(((asg.submitted == 1) & (asg.late == 0)).sum()),
        "asg_late": int(((asg.submitted == 1) & (asg.late == 1)).sum()),
        "asg_missed": int((asg.submitted == 0).sum()),
        "asg_win_total": int(len(asg_win)),
        "asg_win_missed": int((asg_win.submitted == 0).sum()),
        "asg_recent_bad": int(((asg_recent.submitted == 0) | (asg_recent.late == 1)).sum()),
        "asg_recent_total": int(len(asg_recent)),
        "asg_streak": int(streak),
        "asg_streak_subject": streak_subj,
        "quiz_avg": float(quiz.mean()) if len(quiz) else np.nan,
        "quiz_recent": float(q_recent.mean()) if len(q_recent) else np.nan,
        "quiz_earlier": float(q_earlier.mean()) if len(q_earlier) else np.nan,
        "quiz_slope": slope(quiz.values),
        "lab_rate": float(lab["submitted"].mean()) if len(lab) else np.nan,
        "lab_pending": int((lab["submitted"] == 0).sum()),
        "internal_pct": float(internal["pct"].mean()) if len(internal) else np.nan,
        "consistency_std": float(graded.std()) if len(graded) >= 4 else np.nan,
        "subjects": subjects,
        "weekly_att": [{"week": int(w), "pct": round(float(v) * 100, 1)} for w, v in weekly.items()],
        "weekly_quiz": [{"week": int(w), "pct": round(float(v) * 100, 1)} for w, v in quiz.items()],
    }


def assess(f, peer=None):
    peer = peer or {"outlier": False, "anomaly": 0.0, "cohort": ""}
    if f["att_weeks"] < MIN_ATT_WEEKS or f["assess_count"] < MIN_ASSESSMENTS:
        return {"status": "INSUFFICIENT_DATA", "score": None, "factors": [], "confidence": None,
                "reason": f"Only {f['att_weeks']} week(s) of attendance and {f['assess_count']} graded item(s). "
                          f"Need at least {MIN_ATT_WEEKS} weeks and {MIN_ASSESSMENTS} items before raising any alert."}
    factors = []

    def add(key, pts, evidence):
        factors.append({"key": key, "name": FACTOR_NAMES[key], "points": pts, "evidence": evidence, "action": ACTIONS[key]})

    worst = f["subjects"][0] if f["subjects"] else None
    if f["att_overall"] < 0.75:
        w_att = min(f["subjects"], key=lambda x: x["attendance"] if not nan(x["attendance"]) else 9)
        add("attendance_low", 15, f"Overall attendance {f['att_overall']:.0%} (below 75% norm); lowest in "
                                  f"{w_att['subject']} at {w_att['attendance']:.0%}.")
    drop = 0 if nan(f["att_earlier"]) else f["att_earlier"] - f["att_recent"]
    if drop >= 0.15:
        add("attendance_decline", 25, f"Attendance fell from {f['att_earlier']:.0%} to {f['att_recent']:.0%} in the last "
                                      f"{RECENT_WEEKS} weeks (trend {f['att_slope']*100:+.1f} pts/week).")
    if f["asg_win_total"] and f["asg_win_missed"] / f["asg_win_total"] >= 0.2:
        add("assignment_completion", 10, f"{f['asg_win_missed']} of last {f['asg_win_total']} assignments missed "
                                         f"(all-time: {f['asg_completed']} on time, {f['asg_late']} late, {f['asg_missed']} missed).")
    if f["asg_streak"] >= 2:
        add("submission_trend", 20, f"{f['asg_streak']} late/missed submissions in a row in {f['asg_streak_subject']}; "
                                    f"{f['asg_recent_bad']}/{f['asg_recent_total']} recent submissions late or missed.")
    if not nan(f["quiz_avg"]) and f["quiz_avg"] < 0.5:
        add("quiz_low", 10, f"Quiz average {f['quiz_avg']:.0%}.")
    qdrop = 0 if nan(f["quiz_earlier"]) or nan(f["quiz_recent"]) else f["quiz_earlier"] - f["quiz_recent"]
    if qdrop >= 0.15:
        add("quiz_decline", 20, f"Quiz average dropped from {f['quiz_earlier']:.0%} to {f['quiz_recent']:.0%} "
                                f"(trend {f['quiz_slope']*100:+.1f} pts/test).")
    if not nan(f["lab_rate"]) and f["lab_rate"] < 0.7:
        add("lab_incomplete", 10, f"{f['lab_pending']} lab experiment(s) pending ({f['lab_rate']:.0%} completed).")
    if not nan(f["internal_pct"]) and f["internal_pct"] < 0.5:
        add("internal_low", 10, f"Internal assessment average {f['internal_pct']:.0%}.")
    if worst and len(f["subjects"]) > 1 and not nan(worst["health"]):
        others = np.nanmean([x["health"] for x in f["subjects"][1:]])
        if others - worst["health"] >= 0.15:
            add("subject_weak", 10, f"{worst['subject']} is the weak spot: {worst['health']:.0%} subject health vs "
                                    f"{others:.0%} in other subjects.")
    if not nan(f["consistency_std"]) and f["consistency_std"] > 0.22:
        add("inconsistent", 5, f"Scores swing widely across assessments (std dev {f['consistency_std']*100:.0f} pts).")
    if peer["outlier"] and factors:
        add("peer_outlier", 10, f"Isolation Forest: profile unusual vs {peer['cohort']} peers (anomaly {peer['anomaly']:.2f}).")

    factors.sort(key=lambda x: -x["points"])
    score = min(sum(x["points"] for x in factors), 100)
    keys = {x["key"] for x in factors}
    distinct = len(keys - {"peer_outlier"})
    attendance_only = keys <= {"attendance_low", "attendance_decline", "peer_outlier"}
    if score >= ALERT_POINTS and distinct >= ALERT_MIN_FACTORS and not attendance_only:
        status = "SUPPORT_SUGGESTED"
    elif score >= WATCH_POINTS:
        status = "WATCH"
    else:
        status = "OK"
    coverage = min(f["att_weeks"] / 10, 1) * 0.5 + min(f["assess_count"] / 40, 1) * 0.5
    conf_val = coverage * 0.6 + min(distinct / 4, 1) * 0.3 + (0.1 if peer["outlier"] else 0)
    confidence = "High" if conf_val >= 0.7 else "Medium" if conf_val >= 0.45 else "Low"
    reason = {"SUPPORT_SUGGESTED": f"{distinct} independent indicators point the same way.",
              "WATCH": "Some indicators moved; not enough independent evidence for an alert"
                       + (" (attendance alone is never enough)." if attendance_only and factors else "."),
              "OK": "No meaningful negative change detected."}[status]
    return {"status": status, "score": score, "factors": factors, "confidence": confidence,
            "confidence_value": round(conf_val, 2), "reason": reason}


def timeline_for(sid, a, p, last_w):
    """Early Warning Timeline: re-run the engine as if it were week 4, 5, ... (no future data leakage)."""
    out, first = [], None
    for w in range(4, last_w + 1):
        r = assess(features_for(sid, a, p, upto=w))
        out.append({"week": w, "status": r["status"], "score": r["score"], "signals": [x["name"] for x in r["factors"]]})
        if first is None and r["status"] in ("WATCH", "SUPPORT_SUGGESTED"):
            first = {"week": w, "status": r["status"], "signals": [x["name"] for x in r["factors"]]}
    return out, first


def recovery_roadmap(r):
    """Personalized Recovery Roadmap - 4-week plan built from the identified factors."""
    if r["status"] in ("OK", "INSUFFICIENT_DATA"):
        return []
    keys = [x["key"] for x in r["factors"]]
    f = r["features"]
    worst = f["subjects"][0]["subject"] if f["subjects"] else "weakest subject"
    plan = [{"week": 1, "goal": "Faculty/mentor conversation; agree on targets with the student",
             "target": "Meeting done; student self-assessment collected"}]
    w2 = []
    if {"attendance_low", "attendance_decline"} & set(keys):
        w2.append(f"Attendance >= 85% this week (currently {f['att_recent']:.0%} recently)")
    if {"submission_trend", "assignment_completion"} & set(keys):
        w2.append(f"Submit all pending assignments, starting with {f['asg_streak_subject'] or worst}")
    if "lab_incomplete" in keys:
        w2.append(f"Complete {f['lab_pending']} pending lab experiment(s) in make-up slot")
    plan.append({"week": 2, "goal": "Fix the fastest-recoverable gaps", "target": "; ".join(w2) or "Maintain attendance and submissions"})
    w3 = []
    if {"quiz_decline", "quiz_low", "subject_weak", "internal_low"} & set(keys):
        w3.append(f"2 peer-learning / doubt sessions in {worst}; practice quiz score >= 60%")
    plan.append({"week": 3, "goal": "Rebuild understanding in weak subject", "target": "; ".join(w3) or "Keep consistency across subjects"})
    plan.append({"week": 4, "goal": "Review with faculty using the Intervention Tracker",
                 "target": "Risk score below 20 (status OK) - re-check via Digital Twin"})
    return plan


def peer_recommendations(sid, res):
    """Peer Learning Recommendation - same branch+semester classmates strong in the student's weakest subject."""
    r = res[sid]
    if not r["features"]["subjects"] or r["status"] in ("OK", "INSUFFICIENT_DATA"):
        return None
    weak = r["features"]["subjects"][0]["subject"]
    cands = []
    for oid, o in res.items():
        if oid == sid or o["branch"] != r["branch"] or o["semester"] != r["semester"] or o["status"] != "OK":
            continue
        s = next((x for x in o["features"]["subjects"] if x["subject"] == weak), None)
        if s and not nan(s["quiz"]):
            cands.append((s["quiz"], oid, o["section"]))
    cands.sort(reverse=True)
    return {"subject": weak, "peers": [{"student_id": c[1], "section": c[2], "quiz_avg": round(c[0] * 100)} for c in cands[:3]]}


def build():
    s, a, p = load()
    A, P = dict(tuple(a.groupby("student_id"))), dict(tuple(p.groupby("student_id")))
    empty_a, empty_p = a.iloc[0:0], p.iloc[0:0]
    rows = {sid: features_for(sid, A.get(sid, empty_a), P.get(sid, empty_p)) for sid in s.student_id}
    ml_cols = ["att_overall", "att_slope", "asg_missed", "quiz_slope", "lab_rate", "internal_pct"]
    peer = {sid: {"outlier": False, "anomaly": 0.0, "cohort": ""} for sid in rows}
    for (br, sem), g in s.groupby(["branch", "semester"]):
        ids = [i for i in g.student_id if rows[i]["att_weeks"] >= MIN_ATT_WEEKS]
        for i in g.student_id:
            peer[i]["cohort"] = f"{br} sem {sem}"
        if len(ids) < 8:
            continue
        X = pd.DataFrame([{c: rows[i][c] for c in ml_cols} for i in ids]).fillna(0).values
        iso = IsolationForest(n_estimators=200, contamination=0.15, random_state=0).fit(X)
        for i, sc, pr in zip(ids, -iso.score_samples(X), iso.predict(X)):
            peer[i].update(outlier=bool(pr == -1), anomaly=float(sc))

    res = {}
    for _, r in s.iterrows():
        sid = r.student_id
        out = assess(rows[sid], peer[sid])
        tl, first = timeline_for(sid, A.get(sid, empty_a), P.get(sid, empty_p), rows[sid]["last_week"]) if out["status"] != "INSUFFICIENT_DATA" else ([], None)
        # Smart Alert Prioritization: severity x confidence + urgency of recent decline
        pr = 0.0
        if out["status"] in ("SUPPORT_SUGGESTED", "WATCH"):
            urg = 15 if any(x["key"] in ("attendance_decline", "quiz_decline", "submission_trend") for x in out["factors"]) else 0
            pr = round(out["score"] * (out["confidence_value"] or 0.5) + urg, 1)
        res[sid] = {"student_id": sid, "branch": r.branch, "semester": int(r.semester), "section": r.section,
                    "prev_sgpa": float(r.prev_sgpa), **out, "features": rows[sid], "peer": peer[sid],
                    "timeline": tl, "first_signal": first, "priority": pr}
    for sid in res:
        res[sid]["roadmap"] = recovery_roadmap(res[sid])
        res[sid]["peer_learning"] = peer_recommendations(sid, res)
    STATE.update(results=res, students=s, progress=p)
    STATE["workload"] = workload(s, p)


def workload(s, p):
    """Smart Workload Detector - weeks where deadlines cluster for a cohort, and whether submissions suffer."""
    m = p.merge(s[["student_id", "branch", "semester"]], on="student_id")
    out = []
    for (br, sem), g in m.groupby(["branch", "semester"]):
        per_week = g.drop_duplicates(["subject", "week", "type"]).groupby("week").size()
        asg = g[g.type == "assignment"]
        miss_by_week = asg.groupby("week").apply(lambda x: 1 - x.submitted.mean(), include_groups=False)
        for w, n in per_week.items():
            if n >= 8:
                out.append({"cohort": f"{br} sem {sem}", "week": int(w), "deadlines": int(n),
                            "types": g[g.week == w].drop_duplicates(["subject", "type"]).type.value_counts().to_dict(),
                            "missed_rate": round(float(miss_by_week.get(w, np.nan)) * 100, 1) if w in miss_by_week else None})
    return sorted(out, key=lambda x: -x["deadlines"])


def clean(o):
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def _candidates(httpx):
    """Models this key can use, best first. Cached after first success."""
    global GROQ_CANDIDATES
    if GROQ_MODEL:
        return [GROQ_MODEL]
    if GROQ_CANDIDATES:
        return GROQ_CANDIDATES
    try:
        r = httpx.get("https://api.groq.com/openai/v1/models", timeout=10, headers={"Authorization": f"Bearer {GROQ_KEY}"})
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", [])]
        chat = [m for m in ids if not any(x in m for x in ("whisper", "tts", "guard", "playai", "embed", "orpheus", "compound"))]
        GROQ_CANDIDATES = [m for m in GROQ_PREFERRED if m in ids] + [m for m in chat if m not in GROQ_PREFERRED]
    except Exception as e:
        LLM_STATUS["error"] = f"model list failed: {type(e).__name__}: {e}"
        GROQ_CANDIDATES = GROQ_PREFERRED[:]
    return GROQ_CANDIDATES


def llm(system, user, max_tokens=350):
    global GROQ_MODEL
    if not GROQ_KEY:
        LLM_STATUS.update(ok=False, error="No groq_api_key found in .env")
        return None
    try:
        import httpx
    except ImportError:
        LLM_STATUS.update(ok=False, error="httpx not installed - run: pip install httpx")
        return None
    errors = []
    for model in _candidates(httpx)[:5]:
        body = {"model": model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in model:  # reasoning models: keep reasoning short so the answer isn't empty
            body.update(reasoning_effort="low", max_tokens=max_tokens + 1500)
        if "qwen3" in model:
            body.update(reasoning_format="hidden", max_tokens=max_tokens + 1500)
        try:
            r = httpx.post("https://api.groq.com/openai/v1/chat/completions", timeout=30,
                           headers={"Authorization": f"Bearer {GROQ_KEY}"}, json=body)
            if r.status_code != 200:
                errors.append(f"{model}: HTTP {r.status_code} {r.text[:200]}")
                if r.status_code in (401, 403):
                    break  # bad key - other models won't help
                continue
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if "<think>" in text:
                text = text.split("</think>")[-1].strip()
            if not text:
                errors.append(f"{model}: empty response")
                continue
            GROQ_MODEL = model
            LLM_STATUS.update(ok=True, model=model, error=None)
            return text
        except Exception as e:
            errors.append(f"{model}: {type(e).__name__}: {e}")
    LLM_STATUS.update(ok=False, error=" | ".join(errors) or "unknown")
    print("[LLM]", LLM_STATUS["error"])
    return None


def faculty_note(r):
    if r["status"] == "INSUFFICIENT_DATA":
        return f"No recommendation for {r['student_id']}: {r['reason']}"
    if not r["factors"]:
        return f"{r['student_id']} shows no meaningful negative change. No action needed."
    ev = " ".join(f["evidence"] for f in r["factors"])
    sr = SELF_REPORTS.get(r["student_id"])
    note = llm("You write 3-sentence supportive notes for faculty. Use ONLY the facts given. Never label, diagnose "
               "or suggest discipline. Suggest support; faculty decides.",
               f"Student {r['student_id']}. Evidence: {ev}" + (f" Student's own self-assessment: {sr[-1]['text']}" if sr else ""))
    return note or (f"{r['student_id']} may benefit from additional support. Evidence: {ev} "
                    f"Suggested first step: {r['factors'][0]['action']} This is a suggestion for faculty review, not a judgement.")


# --- API -------------------------------------------------------------------
@app.on_event("startup")
def _startup():
    build()


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/architecture")
def architecture():
    return FileResponse(BASE / "static" / "architecture.html")


@app.get("/architecture.png")
def architecture_png():
    return FileResponse(BASE / "architecture.png")


@app.get("/api/summary")
def summary():
    rs = STATE["results"].values()
    counts = {k: 0 for k in ["SUPPORT_SUGGESTED", "WATCH", "OK", "INSUFFICIENT_DATA"]}
    fc = {}
    for r in rs:
        counts[r["status"]] += 1
        for f in r["factors"]:
            fc[f["name"]] = fc.get(f["name"], 0) + 1
    lead = [r["features"]["last_week"] - r["first_signal"]["week"] for r in rs
            if r["status"] == "SUPPORT_SUGGESTED" and r["first_signal"]]
    return {"total": len(STATE["results"]), "counts": counts, "factor_counts": fc, "reviewed": len(REVIEWS),
            "llm": bool(GROQ_KEY), "avg_lead_weeks": round(float(np.mean(lead)), 1) if lead else None,
            "assumptions": ["Attendance below 75% is a concern (common university norm).",
                            f"'Recent' = last {RECENT_WEEKS} weeks; a drop of 15+ points vs earlier weeks is meaningful.",
                            f"Need {MIN_ATT_WEEKS}+ weeks of attendance and {MIN_ASSESSMENTS}+ graded items, else no alert.",
                            f"Alert needs score >= {ALERT_POINTS} AND >= {ALERT_MIN_FACTORS} independent factors; attendance alone never alerts.",
                            "ML (Isolation Forest) only strengthens existing evidence; it never raises an alert by itself.",
                            "Late submission = submitted after deadline; counts with missed in the submission trend.",
                            "Data is synthetic, modelled on public student datasets (UCI Student Performance, OULAD)."]}


@app.get("/api/students")
def students(status: str | None = None, branch: str | None = None):
    out = []
    for r in STATE["results"].values():
        if (status and r["status"] != status) or (branch and r["branch"] != branch):
            continue
        out.append(clean({k: r[k] for k in ["student_id", "branch", "semester", "section", "status", "score",
                                             "confidence", "priority"]}
                         | {"top_factor": r["factors"][0]["evidence"] if r["factors"] else r["reason"],
                            "review": REVIEWS.get(r["student_id"]), "self_report": bool(SELF_REPORTS.get(r["student_id"]))}))
    order = {"SUPPORT_SUGGESTED": 0, "WATCH": 1, "INSUFFICIENT_DATA": 2, "OK": 3}
    return sorted(out, key=lambda x: (order[x["status"]], -(x["priority"] or 0)))


@app.get("/api/priority-queue")
def priority_queue(limit: int = 10):
    """Smart Alert Prioritization - who faculty should review first."""
    q = [r for r in STATE["results"].values() if r["priority"] > 0 and r["student_id"] not in REVIEWS]
    q.sort(key=lambda r: -r["priority"])
    return [clean({"student_id": r["student_id"], "status": r["status"], "priority": r["priority"],
                   "confidence": r["confidence"], "why": r["factors"][0]["evidence"]}) for r in q[:limit]]


@app.get("/api/students/{sid}")
def student(sid: str):
    r = STATE["results"].get(sid)
    if not r:
        raise HTTPException(404, "student not found")
    return clean({**r, "note": faculty_note(r), "review": REVIEWS.get(sid), "self_reports": SELF_REPORTS.get(sid, [])})


class WhatIf(BaseModel):
    attendance: float | None = None      # target attendance for coming weeks (0-1)
    submit_all: bool = False             # submits every upcoming assignment on time
    quiz: float | None = None            # expected quiz score (0-1)
    labs_done: bool = False              # completes pending labs
    weeks: int = 4                       # simulation horizon


@app.post("/api/students/{sid}/what-if")
def what_if(sid: str, w: WhatIf):
    res = _simulate(sid, w)
    # how many weeks of this behaviour until the student reaches OK?
    # weeks until every *recoverable* factor is cleared (past internal marks / past score spread cannot change)
    FIXED = {"Internal assessment", "Academic consistency"}
    res["fixed_factors"] = [x for x in res["after"]["remaining_factors"] if x in FIXED]
    res["weeks_to_ok"] = None
    for n in range(1, 11):
        sim = _simulate(sid, WhatIf(**{**w.model_dump(), "weeks": n}))["after"]
        if sim["status"] == "OK" or set(sim["remaining_factors"]) <= FIXED:
            res["weeks_to_ok"] = n
            break
    return res


def _simulate(sid: str, w: WhatIf):
    """Academic Digital Twin - append simulated future weeks and re-run the same engine."""
    r = STATE["results"].get(sid)
    if not r:
        raise HTTPException(404, "student not found")
    s, _, p = load()
    a = pd.read_csv(DATA / "attendance.csv")
    sa, sp = a[a.student_id == sid].copy(), p[p.student_id == sid].copy()
    last = int(sa.week.max())
    subs = sorted(sa.subject.unique())
    hist_att = float(sa[sa.week > last - RECENT_WEEKS].present.mean())
    hist_quiz = float(sp[sp.type == "quiz"].pct.tail(4).mean()) if len(sp[sp.type == "quiz"]) else 0.6
    rng = np.random.default_rng(1)
    new_a, new_p = [], []
    for k in range(1, w.weeks + 1):
        wk = last + k
        for subj in subs:
            pa = w.attendance if w.attendance is not None else hist_att
            new_a.append({"student_id": sid, "subject": subj, "week": wk, "present": int(rng.random() < pa)})
            if wk % 2 == 0:
                ok = w.submit_all or rng.random() > 0.5
                new_p.append({"student_id": sid, "subject": subj, "week": wk, "type": "assignment", "submitted": int(ok),
                              "late": 0, "score": 8 if ok else 0, "max_score": 10, "pct": 0.8 if ok else 0})
            if wk % 3 == 0:
                q = w.quiz if w.quiz is not None else hist_quiz
                new_p.append({"student_id": sid, "subject": subj, "week": wk, "type": "quiz", "submitted": 1, "late": 0,
                              "score": q * 20, "max_score": 20, "pct": q})
    if w.labs_done:
        sp.loc[sp.type == "lab", ["submitted", "score", "pct"]] = [1, 10, 1.0]
    a2 = pd.concat([sa, pd.DataFrame(new_a)], ignore_index=True)
    p2 = pd.concat([sp, pd.DataFrame(new_p)], ignore_index=True) if new_p else sp
    f2 = features_for(sid, a2, p2)
    after = assess(f2, r["peer"] if r["peer"]["outlier"] and not (w.submit_all and (w.attendance or 0) >= 0.85) else None)
    return clean({"before": {"status": r["status"], "score": r["score"]},
                  "after": {"status": after["status"], "score": after["score"],
                            "remaining_factors": [x["name"] for x in after["factors"]]},
                  "scenario": w.model_dump()})


class Review(BaseModel):
    decision: str
    comment: str = ""


@app.post("/api/students/{sid}/review")
def review(sid: str, body: Review):
    r = STATE["results"].get(sid)
    if not r:
        raise HTTPException(404, "student not found")
    REVIEWS[sid] = {**body.model_dump(), "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "baseline": {"score": r["score"], "status": r["status"],
                                 "att_recent": r["features"]["att_recent"], "quiz_recent": r["features"]["quiz_recent"]}}
    return {"ok": True, "review": clean(REVIEWS[sid])}


@app.get("/api/interventions")
def interventions():
    """Intervention Effectiveness Tracker - baseline at intervention vs current indicators."""
    out = []
    for sid, rv in REVIEWS.items():
        r = STATE["results"][sid]
        b = rv["baseline"]
        out.append(clean({"student_id": sid, "decision": rv["decision"], "since": rv["at"],
                          "baseline_score": b["score"], "current_score": r["score"],
                          "baseline_att": b["att_recent"], "current_att": r["features"]["att_recent"],
                          "baseline_quiz": b["quiz_recent"], "current_quiz": r["features"]["quiz_recent"],
                          "change": None if b["score"] is None or r["score"] is None else r["score"] - b["score"]}))
    return out


class SelfReport(BaseModel):
    category: str     # e.g. "Health", "Family", "Subject difficulty", "Workload", "Other"
    text: str = ""


@app.post("/api/students/{sid}/self-report")
def self_report(sid: str, body: SelfReport):
    """Student Self-Assessment - voluntary context; never changes the score, shown to faculty."""
    if sid not in STATE["results"]:
        raise HTTPException(404, "student not found")
    SELF_REPORTS.setdefault(sid, []).append({**body.model_dump(), "at": datetime.now().strftime("%Y-%m-%d %H:%M")})
    return {"ok": True}


@app.get("/api/workload")
def get_workload():
    return STATE["workload"]


class Ask(BaseModel):
    question: str


@app.post("/api/ask")
def ask(body: Ask):
    """AI Academic Assistant - LLM answers using a compact, computed summary of all students (no raw guessing)."""
    rs = list(STATE["results"].values())
    ql = body.question.lower()
    subjects = {x["subject"].lower() for r in rs for x in r["features"]["subjects"]}
    import re as _re
    want_br = [b for b in ("cse", "ece", "me") if _re.search(rf"\b{b}\b", ql)]
    want_sub = [x for x in subjects if _re.search(rf"\b{_re.escape(x)}\b", ql)]
    pool = [r for r in rs if (not want_br or r["branch"].lower() in want_br)
            and (not want_sub or any(x["subject"].lower() in want_sub for x in r["features"]["subjects"]))]
    if not any(w in ql for w in ("all", "ok", "every", "insufficient")):
        pool = [r for r in pool if r["status"] != "OK"] or pool  # keep prompt small: flagged students first
    pool = sorted(pool, key=lambda r: -r["priority"])[:45]

    def row(r):
        f = r["features"]
        subj = ", ".join(f"{x['subject']} att {x['attendance']:.0%} quiz {x['quiz']:.0%}" for x in f["subjects"]
                         if not nan(x["attendance"]) and not nan(x["quiz"]) and (not want_sub or x["subject"].lower() in want_sub))
        return (f"{r['student_id']}|{r['branch']} s{r['semester']}|{r['status']}|score {r['score']}|"
                f"att {0 if nan(f['att_overall']) else f['att_overall']:.0%} (recent {0 if nan(f['att_recent']) else f['att_recent']:.0%})|"
                f"quiz {0 if nan(f['quiz_avg']) else f['quiz_avg']:.0%}|{subj}|{'; '.join(x['name'] for x in r['factors'][:3])}")
    table = [row(r) for r in pool]
    ans = llm("You are an academic assistant for faculty. Answer ONLY from the student table given. Be concise, use "
              "bullet points, cite student IDs and numbers. Never label students or suggest discipline; frame as "
              "support. If the table doesn't contain the answer, say so.",
              "Table (id|cohort|status|score|attendance|quiz avg|subject detail|top factors):\n" + "\n".join(table)
              + f"\n\nQuestion: {body.question}", max_tokens=500)
    if ans:
        return {"answer": ans, "source": f"Groq {GROQ_MODEL}"}
    return {"answer": "LLM unavailable - matching students by priority:\n" + "\n".join(table[:8]),
            "source": f"fallback (reason: {LLM_STATUS['error']})"}


@app.get("/api/llm-status")
def llm_status():
    """Quick diagnostic: open http://localhost:8000/api/llm-status"""
    out = llm("Reply with the single word OK.", "ping", max_tokens=5)
    return {"key_loaded": bool(GROQ_KEY), "reply": out, **LLM_STATUS}


@app.get("/api/test-all")
def test_all():
    lines = ["student_id,branch,semester,status,score,confidence,priority,first_signal_week,weak_subject,factors"]
    for r in STATE["results"].values():
        lines.append(",".join(str(x) for x in [
            r["student_id"], r["branch"], r["semester"], r["status"], r["score"] if r["score"] is not None else "",
            r["confidence"] or "", r["priority"], r["first_signal"]["week"] if r["first_signal"] else "",
            r["features"]["subjects"][0]["subject"] if r["features"]["subjects"] else "",
            "|".join(f["key"] for f in r["factors"])]))
    return PlainTextResponse("\n".join(lines), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=all_students_report.csv"})


@app.post("/api/reload")
def reload():
    build()
    return {"ok": True, "students": len(STATE["results"])}
