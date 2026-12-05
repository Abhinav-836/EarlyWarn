# EarlyWarn: AI academic early warning

**🏆 Winner, TCS Tech Day 2026 hackathon** (Tata Consultancy Services, Academic Alliances Group) at C.V. Raman Global University.
Built by **Team Precursors** in the 60-minute surprise final round, after being shortlisted in the top 20 of about 70 teams.

EarlyWarn spots students whose academics are starting to slip, explains *why* in plain language, and suggests support
before the end-of-semester results arrive. The principle: **AI suggests support, faculty decides.** No labels, and no
disciplinary use.

![Architecture](architecture.png)

## What it does

- **Watches 10 factors** per student: attendance %, attendance decline, assignment completion, late or missed
  submissions, quiz scores and their trend, lab completion, internal assessment, subject-wise performance and consistency.
- **Raises an alert only with real evidence**: a score of at least 45 *and* at least 2 independent factors.
  Low attendance alone never triggers an alert.
- **Says "insufficient data" instead of guessing** when there are fewer than 6 weeks of attendance or fewer than
  6 graded items.
- **Explains every alert**: which factors fired, the first week a signal appeared, and the weakest subject.

### Features
Academic digital twin (what-if: how many weeks of better attendance and submissions until a student is back to OK), subject root cause, early-warning timeline,
explainable scores, personalised recovery roadmap, intervention tracker, AI assistant (Q&A), student self-assessment,
peer-learning suggestions, workload detector, alert priority queue, and insufficient-evidence detection.

## How the AI works

1. **Trend detection**: a linear-regression slope over weekly attendance and quiz scores catches a decline early.
2. **Peer comparison**: an Isolation Forest (scikit-learn) flags students who are unusual compared with their own
   branch and semester. It only strengthens evidence that already exists; it never raises an alert on its own.
3. **Explainable rules**: every factor adds a visible number of points, so faculty can see exactly where a score came from.
4. **Optional LLM** (Groq, Llama 3.1): writes a short faculty note and answers questions, using only the numbers
   computed above. Without an API key it falls back to a template, so everything still works.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Open <http://localhost:8000> for the dashboard and <http://localhost:8000/architecture> for the diagram.

**Optional AI assistant:** copy `.env.example` to `.env` and add your Groq API key.

**Data:** 100 synthetic students in `data/` (no real student data). Regenerate with `python generate_data.py`.

## API

| Method | Path | What it returns |
|---|---|---|
| GET | `/api/summary` | Counts by status and the most common factors |
| GET | `/api/students` | All students with status, score and factors |
| GET | `/api/priority-queue` | Alerts ordered by urgency |
| GET | `/api/students/{id}` | Full explanation, timeline and recovery roadmap |
| POST | `/api/students/{id}/what-if` | Digital twin: the score under changed inputs |
| POST | `/api/students/{id}/review` | Faculty marks an alert as reviewed |
| POST | `/api/students/{id}/self-report` | Student self-assessment |
| GET | `/api/interventions` | Intervention effectiveness tracker |
| GET | `/api/workload` | Weeks with too many deadlines at once |
| POST | `/api/ask` | AI assistant question |
| GET | `/api/test-all` | Every student's result as CSV |

## Tech

Python, FastAPI, pandas, NumPy, scikit-learn, Groq API, and plain HTML/JS for the dashboard.

## Team

Team Precursors, C.V. Raman Global University, Bhubaneswar.
Abhinav Ashutosh ([GitHub](https://github.com/Abhinav-836) · [LinkedIn](https://www.linkedin.com/in/abhinav-ashutosh-dev)) and teammates.
