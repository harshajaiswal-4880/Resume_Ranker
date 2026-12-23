from pathlib import Path

import streamlit as st  # type: ignore[import-not-found]

from ranker import rank_resumes, to_dataframe
from ranker.parser import ResumeError, extract_text
from ranker.scoring import DEFAULT_WEIGHTS

SAMPLES = Path(__file__).parent / "samples"

st.set_page_config(page_title="Resume Ranker", layout="wide")
st.title("Resume Ranker")
st.caption("A screening aid. Check the resume itself before making any hiring decision.")

with st.sidebar:
    st.header("Score weights")
    weights = {k: st.slider(k.title(), 0.0, 1.0, v, 0.05) for k, v in DEFAULT_WEIGHTS.items()}

use_samples = st.toggle("Use the sample data")
files, job_text = [], ""
left, right = st.columns(2)
with left:
    st.subheader("Resumes")
    if use_samples:
        files = [(p.name, p.read_bytes()) for p in sorted((SAMPLES / "resumes").iterdir())]
        st.write(f"{len(files)} sample resumes loaded.")
    else:
        uploads = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True)
        files = [(u.name, u.getvalue()) for u in uploads or []]
with right:
    st.subheader("Job description")
    if use_samples:
        jobs = {p.stem.replace("_", " ").title().replace("Ai ", "AI ").replace("Ml ", "ML ").replace("Genai", "Gen AI"): p for p in sorted((SAMPLES / "jobs").iterdir())}
        chosen = jobs[st.selectbox("Sample job", list(jobs))]
        job_text = extract_text(chosen.name, chosen.read_bytes())
        st.text(job_text)
    else:
        upload = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"], key="job")
        typed = st.text_area("Or paste it here", height=220)
        job_text = typed
        if upload:
            try:
                job_text = extract_text(upload.name, upload.getvalue())
            except ResumeError as exc:
                st.error(f"Job description: {exc}")

if not files or not job_text.strip():
    st.info("Add at least one resume and a job description.")
    st.stop()
if not any(weights.values()):
    st.warning("Set at least one weight above zero.")
    st.stop()

job, candidates, errors = rank_resumes(files, job_text, weights)
for name, message in errors:
    st.warning(f"Skipped {name}: {message}")
if not candidates:
    st.stop()
if not (job.required or job.preferred):
    st.warning("No known skills found in the job description. Add them to data/skills.json.")

st.subheader("Ranking")
st.caption(f"Required: {', '.join(job.required) or 'none'}  |  "
           f"Preferred: {', '.join(job.preferred) or 'none'}  |  Minimum years: {job.min_years:g}")
table = to_dataframe(candidates)
st.dataframe(
    table[["rank", "name", "match_score", "tfidf_similarity", "skill_match_pct",
           "years_experience", "top_skills"]],
    hide_index=True, width="stretch",
    column_config={"match_score": st.column_config.ProgressColumn(
        "match_score", min_value=0, max_value=100, format="%.1f")})
st.download_button("Download CSV report", table.to_csv(index=False).encode("utf-8-sig"),
                   "candidate_ranking.csv", "text/csv")

st.subheader("Candidate reports")
for c in candidates:
    with st.expander(f"#{c.rank}  {c.name}  ({c.score}/100)"):
        st.text(c.summary)
        st.text(f"File: {c.file}\nEmail: {c.email}\nPhone: {c.phone}\n"
                f"Top skills: {', '.join(c.top_skills)}")
        for title in ("skills", "experience", "education"):
            st.markdown(f"**{title.title()}**")
            st.text(c.sections.get(title) or "Not detected")
