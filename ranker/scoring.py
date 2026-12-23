"""Job description analysis and match scoring."""
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .extract import extract_skills
from .preprocess import preprocess

DEFAULT_WEIGHTS = {"similarity": 0.4, "skills": 0.45, "experience": 0.15}
PREFERRED_WEIGHT = 0.5  # a "nice to have" skill counts half as much as a required one
PREFERRED_HEADING = re.compile(
    r"^\W*(preferred|nice[\s-]to[\s-]have|good[\s-]to[\s-]have|bonus|desirable)\b", re.I)
OTHER_HEADING = re.compile(r"^\W*[A-Za-z][A-Za-z '&/]{2,40}:\s*$")


@dataclass
class Job:
    text: str
    required: list[str]
    preferred: list[str]
    min_years: float


def parse_job(text: str) -> Job:
    required, preferred = [], []
    in_preferred = False
    for line in text.splitlines():
        if PREFERRED_HEADING.match(line):
            in_preferred = True
        elif OTHER_HEADING.match(line):
            in_preferred = False
        (preferred if in_preferred else required).append(line)
    req = set(extract_skills("\n".join(required)))
    pref = set(extract_skills("\n".join(preferred))) - req
    years = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:\+|(?:-|–|to)\s*\d+)?\s*years?(?:\s+of)?(?:\s+[\w-]+){0,3}\s+experience"
        r"|(?:minimum|at least)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*years?", text, re.I)
    min_years = float(years.group(1) or years.group(2)) if years else 0.0
    return Job(text, sorted(req), sorted(pref), min_years)


def tfidf_similarities(job_text: str, resume_texts: list[str]) -> list[float]:
    """Cosine similarity of each resume to the job, using unigrams and bigrams."""
    if not resume_texts:
        return []
    vectorizer = TfidfVectorizer(analyzer=_ngrams, sublinear_tf=True)
    matrix = vectorizer.fit_transform([job_text, *resume_texts])
    return [float(x) for x in cosine_similarity(matrix[0], matrix[1:])[0]]


def _ngrams(text: str) -> list[str]:
    tokens = preprocess(text)
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def skill_coverage(job: Job, skills: dict[str, int]) -> float | None:
    total = len(job.required) + PREFERRED_WEIGHT * len(job.preferred)
    if not total:
        return None
    hit = sum(s in skills for s in job.required)
    hit += PREFERRED_WEIGHT * sum(s in skills for s in job.preferred)
    return hit / total


def final_score(parts: dict[str, float | None], weights: dict[str, float]) -> float:
    """Weighted mean on a 0-100 scale. Parts the job does not specify are left out."""
    used = {k: w for k, w in weights.items() if parts[k] is not None and w > 0}
    if not used:
        return 0.0
    return round(100 * sum(parts[k] * w for k, w in used.items()) / sum(used.values()), 1)
