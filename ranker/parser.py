"""Turn a PDF, DOCX or text file into plain text."""
import io
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from PyPDF2 import PdfReader

SUPPORTED = {".pdf", ".docx", ".txt"}


class ResumeError(ValueError):
    """A file that cannot be read as a resume."""


def _docx_lines(element) -> list[str]:
    """Paragraphs in reading order, including those inside tables and text boxes."""
    fallback = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
    lines = []
    for paragraph in element.iter(qn("w:p")):
        # Word stores a second copy of each text box for older versions: skip it.
        if any(a.tag == fallback for a in paragraph.iterancestors()):
            continue
        parts = []
        for run in paragraph.iter(qn("w:r")):
            if next(run.iterancestors(qn("w:p"))) is not paragraph:
                continue  # belongs to a text box nested in this paragraph
            for node in run:
                if node.tag == qn("w:t"):
                    parts.append(node.text or "")
                elif node.tag == qn("w:tab"):
                    parts.append(" ")
                elif node.tag in (qn("w:br"), qn("w:cr")):
                    parts.append("\n")
        lines.append("".join(parts))
    return lines


def _docx_text(data: bytes) -> str:
    document = Document(io.BytesIO(data))
    lines = _docx_lines(document.element.body)
    # Names and contact details are often placed in the page header.
    header = []
    for section in document.sections:
        if not section.header.is_linked_to_previous:
            header += [l for l in _docx_lines(section.header._element) if l.strip()]
    return "\n".join([*dict.fromkeys(header), *lines])


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ResumeError(f"unsupported file type '{suffix}' (use PDF, DOCX or TXT)")
    if suffix == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    elif suffix == ".docx":
        try:
            text = _docx_text(data)
        except Exception as exc:  # bad zip, missing parts, broken XML
            raise ResumeError(f"could not read DOCX ({exc})") from exc
    else:
        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:  # PyPDF2 raises many types on damaged files
            raise ResumeError(f"could not read PDF ({exc})") from exc
    if len(text.strip()) < 30:
        raise ResumeError("no readable text (a scanned PDF needs OCR first)")
    return text
