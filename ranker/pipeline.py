"""End-to-end: files in, ranked candidates out."""
from dataclasses import dataclass, field

import pandas as pd

from . import extract, scoring
from .parser import ResumeError, extract_text


@dataclass
class Candidate:
    file: str
    name: str
    email: str
    phone: str
    years: float
    skills: dict[str, int]
    sections: dict[str, str]
    similarity: float = 0.0
    skill_match: float | None = None
    score: float = 0.0
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    preferred_matched: list[str] = field(default_factory=list)
    top_skills: list[str] = field(default_factory=list)
    summary: str = ""
    rank: int = 0


def _parse(filename: str, text: str) -> Candidate:
    sections = extract.split_sections(text)
    email = extract.EMAIL.search(text)
    phone = extract.PHONE.search(sections["header"])
    return Candidate(
        file=filename,
        name=extract.extract_name(text, filename),
        email=email.group() if email else "",
        phone=phone.group().strip() if phone else "",
        years=extract.experience_years(sections.get("experience", ""), text),
        skills=extract.extract_skills(text),
        sections=sections,
    )


def _scoring_text(c: Candidate) -> str:
    """Resume content without the header, so names and addresses do not affect scores."""
    body = "\n".join(v for k, v in c.sections.items() if k not in ("header", "other"))
    return body or c.sections["header"]


def _summarise(c: Candidate, job: scoring.Job) -> str:
    parts = [f"{c.name} ranks #{c.rank} with a match score of {c.score}/100."]
    if job.required:
        parts.append(f"Has {len(c.matched)} of {len(job.required)} required skills"
                     + (f"; not found: {', '.join(c.missing)}." if c.missing else "."))
    if job.preferred:
        parts.append(f"Has {len(c.preferred_matched)} of {len(job.preferred)} preferred skills.")
    note = f"About {c.years:g} years of experience detected"
    if job.min_years:
        note += (f" ({'meets' if c.years >= job.min_years else 'below'} "
                 f"the {job.min_years:g}-year requirement)")
    parts.append(note + ".")
    absent = [s for s in ("skills", "experience", "education") if not c.sections.get(s)]
    if absent:
        parts.append(f"Review manually: no {', '.join(absent)} section detected.")
    return " ".join(parts)


def rank_resumes(files: list[tuple[str, bytes]], job_text: str,
                 weights: dict[str, float] | None = None):
    """files: (filename, bytes). Returns (job, ranked candidates, errors)."""
    if not job_text.strip():
        raise ValueError("the job description is empty")
    weights = weights or scoring.DEFAULT_WEIGHTS
    job = scoring.parse_job(job_text)
    candidates, errors = [], []
    for filename, data in files:
        try:
            candidates.append(_parse(filename, extract_text(filename, data)))
        except ResumeError as exc:
            errors.append((filename, str(exc)))

    sims = scoring.tfidf_similarities(job_text, [_scoring_text(c) for c in candidates])
    wanted = job.required + job.preferred
    for c, sim in zip(candidates, sims):
        c.similarity = sim
        c.skill_match = scoring.skill_coverage(job, c.skills)
        c.matched = [s for s in job.required if s in c.skills]
        c.missing = [s for s in job.required if s not in c.skills]
        c.preferred_matched = [s for s in job.preferred if s in c.skills]
        # Skills the job asks for come first, then the most frequently mentioned.
        c.top_skills = sorted(c.skills, key=lambda s: (s not in wanted, -c.skills[s], s))[:6]
        experience = min(c.years / job.min_years, 1.0) if job.min_years else None
        c.score = scoring.final_score(
            {"similarity": sim, "skills": c.skill_match, "experience": experience}, weights)

    candidates.sort(key=lambda c: (-c.score, -c.similarity, c.file))
    for i, c in enumerate(candidates, start=1):
        c.rank = i
        c.summary = _summarise(c, job)
    return job, candidates, errors


def _safe(value: str) -> str:
    """Stop spreadsheet apps from running resume text as a formula."""
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def to_dataframe(candidates: list[Candidate]) -> pd.DataFrame:
    columns = ["rank", "name", "match_score", "tfidf_similarity", "skill_match_pct",
               "years_experience", "top_skills", "missing_required_skills",
               "education", "email", "phone", "file", "summary"]
    rows = [[
        c.rank, _safe(c.name), c.score, round(c.similarity, 3),
        None if c.skill_match is None else round(100 * c.skill_match, 1),
        c.years, "; ".join(c.top_skills), "; ".join(c.missing),
        _safe(" | ".join(l.strip() for l in c.sections.get("education", "").splitlines() if l.strip())),
        _safe(c.email), _safe(c.phone), _safe(c.file), _safe(c.summary),
    ] for c in candidates]
    return pd.DataFrame(rows, columns=columns)
