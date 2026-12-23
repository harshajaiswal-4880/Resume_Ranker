import io
import io
from datetime import date
from pathlib import Path

import pytest

from ranker import rank_resumes, to_dataframe
from docx import Document

from ranker.parser import extract_text
from ranker.extract import experience_years, extract_skills, split_sections
from ranker.preprocess import preprocess
from ranker.scoring import parse_job

SAMPLES = Path(__file__).parent.parent / "samples"


def load():
    return [(p.name, p.read_bytes()) for p in sorted((SAMPLES / "resumes").iterdir())]


def job(name):
    path = next((SAMPLES / "jobs").glob(f"{name}.*"))
    return extract_text(path.name, path.read_bytes())


@pytest.mark.parametrize("role,winner", [
    ("data_scientist", "Priya Sharma"),
    ("backend_engineer", "Rahul Verma"),
    ("frontend_developer", "Sara Khan"),
    ("ai_engineer", "Aisha Thomas"),
    ("ml_engineer", "Vikram Rao"),
    ("genai_engineer", "Kavya Nair"),
])
def test_expected_candidate_ranks_first(role, winner):
    _, candidates, errors = rank_resumes(load(), job(role))
    assert not errors
    assert candidates[0].name == winner
    assert all(0 <= c.score <= 100 for c in candidates)
    assert all(c.sections["education"] and c.sections["experience"] for c in candidates)


def test_skill_boundaries():
    found = extract_skills("JavaScript, C++ and C#. We go fast and excel at r&d.")
    assert set(found) == {"JavaScript", "C++", "C#"}


def test_preprocess_lemmatizes_and_drops_stop_words():
    assert preprocess("The models were running on Node.js and C++") == [
        "model", "run", "node.js", "c++"]


def test_overlapping_jobs_counted_once():
    text = "Jan 2020 - Dec 2021\nJan 2021 - Dec 2022"
    assert experience_years(text, text, date(2026, 12, 1)) == 3.0


def test_inline_heading_and_preferred_skills():
    assert split_sections("A B\nSkills: Python")["skills"] == "Python"
    parsed = parse_job("Python\nNice to have:\n- Docker\nRequirements:\n- SQL")
    assert (parsed.required, parsed.preferred) == (["Python", "SQL"], ["Docker"])


def test_bad_files_are_reported_not_fatal():
    files = load() + [("broken.pdf", b"not a pdf"), ("empty.txt", b""), ("cv.doc", b"x"), ("bad.docx", b"x")]
    _, candidates, errors = rank_resumes(files, job("data_scientist"))
    assert len(candidates) == 8 and len(errors) == 4


def test_formula_text_is_neutralised():
    text = b"Some Person\n=HYPERLINK(1)@x.co\n\nSkills\nPython\n\nEducation\n=1+1 degree"
    _, candidates, _ = rank_resumes([("a.txt", text)], "Python developer")
    assert to_dataframe(candidates)["education"][0].startswith("'=")


def test_docx_reads_header_and_tables_in_order():
    document = Document()
    document.sections[0].header.paragraphs[0].text = "Meera Das"
    document.add_paragraph("Skills")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Python", "LangChain"
    document.add_paragraph("Education")
    buffer = io.BytesIO()
    document.save(buffer)
    lines = [l for l in extract_text("cv.docx", buffer.getvalue()).splitlines() if l]
    assert lines == ["Meera Das", "Skills", "Python", "LangChain", "Education"]
