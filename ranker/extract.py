"""Pull sections, contact details, skills and years of experience from raw text."""
import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

AMBIGUOUS = {"R", "Go", "Excel"}  # ordinary words: match only their aliases
SKILLS_FILE = Path(__file__).resolve().parent.parent / "data" / "skills.json"

HEADINGS = {
    "summary": ["summary", "profile", "objective", "professional summary", "about me"],
    "skills": ["skills", "technical skills", "core competencies", "key skills"],
    "experience": ["experience", "work experience", "professional experience",
                   "employment history", "work history", "internships"],
    "education": ["education", "academic background", "qualifications",
                  "educational qualifications"],
    "projects": ["projects", "personal projects", "academic projects"],
    "certifications": ["certifications", "certificates", "courses"],
    "other": ["achievements", "awards", "interests", "hobbies", "languages",
              "references", "publications"],
}
_HEADING_LOOKUP = {alias: key for key, names in HEADINGS.items() for alias in names}


def split_sections(text: str) -> dict[str, str]:
    """Split on heading lines. Text before the first heading is 'header'."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        head, sep, rest = line.strip().partition(":")
        key = _HEADING_LOOKUP.get(re.sub(r"[^a-z ]", "", head.lower()).strip())
        if key:
            current = key
            sections.setdefault(current, [])
            if sep and rest.strip():  # "Skills: Python, SQL"
                sections[current].append(rest.strip())
        else:
            sections[current].append(line.rstrip())
    return {k: "\n".join(v).strip() for k, v in sections.items()}


EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\w)\+?\d[\d\s()-]{8,}\d")


def extract_name(text: str, filename: str) -> str:
    """First short alphabetic line near the top, else the file name."""
    for line in [l.strip() for l in text.splitlines() if l.strip()][:5]:
        line = re.sub(r"^name\s*:\s*", "", line, flags=re.I)
        words = line.split()
        lowered = line.lower().rstrip(":")
        if (2 <= len(words) <= 4 and lowered not in _HEADING_LOOKUP
                and lowered not in ("curriculum vitae",)
                and all(re.fullmatch(r"[^\W\d_]+(?:['.\-][^\W\d_]*)*\.?", w) for w in words)):
            return line.title() if line.isupper() else line
    return Path(filename).stem.replace("_", " ").title()


@lru_cache(maxsize=1)
def _skill_patterns() -> list[tuple[str, re.Pattern]]:
    catalogue = json.loads(SKILLS_FILE.read_text(encoding="utf-8"))
    patterns = []
    for skills in catalogue.values():
        for name, aliases in skills.items():
            terms = sorted({name.lower(), *aliases} if name not in AMBIGUOUS else set(aliases),
                           key=len, reverse=True)
            body = "|".join(re.escape(t).replace(r"\ ", r"[\s-]+") for t in terms)
            # Custom boundaries so "java" does not match "javascript" and "c++" works.
            patterns.append((name, re.compile(rf"(?<![\w+#])(?:{body})(?![\w+#])", re.I)))
    return patterns


def extract_skills(text: str) -> dict[str, int]:
    """Skill name -> number of mentions."""
    found = {}
    for name, pattern in _skill_patterns():
        count = len(pattern.findall(text))
        if count:
            found[name] = count
    return found


MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}
_MONTH = r"(?:(?P<{0}>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?"
DATE_RANGE = re.compile(
    _MONTH.format("m1") + r"(?P<y1>(?:19|20)\d{2})\s*(?:-|–|—|\bto\b)\s*"
    + _MONTH.format("m2") + r"(?P<y2>(?:19|20)\d{2}|present|current|now)", re.I)


def experience_years(experience: str, full_text: str, today: date | None = None) -> float:
    """Years from job date ranges (overlaps counted once), else a stated 'N years'."""
    today = today or date.today()
    now = today.year * 12 + today.month - 1
    spans = []
    for m in DATE_RANGE.finditer(experience):
        start = int(m["y1"]) * 12 + MONTHS.get((m["m1"] or "jan").lower(), 1) - 1
        if m["y2"].isdigit():
            # End month is inclusive; a bare year means up to January of that year.
            end = int(m["y2"]) * 12 + (MONTHS[m["m2"].lower()] if m["m2"] else 0)
        else:
            end = now
        end = min(end, now)
        if end > start:
            spans.append((start, end))
    if spans:
        total, last_end = 0, 0
        for start, end in sorted(spans):
            total += max(0, end - max(start, last_end))
            last_end = max(last_end, end)
        return round(total / 12, 1)
    stated = re.findall(r"(\d+(?:\.\d+)?)\+?\s*years?(?:\s+of)?(?:\s+\w+){0,2}\s+experience",
                        full_text, re.I)
    return max(map(float, stated), default=0.0)
