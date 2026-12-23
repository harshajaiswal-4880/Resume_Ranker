import argparse
import sys
from pathlib import Path

from ranker import rank_resumes, to_dataframe
from ranker.parser import SUPPORTED, ResumeError, extract_text
from ranker.scoring import DEFAULT_WEIGHTS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Rank resumes against a job description.")
    ap.add_argument("--resumes", type=Path, required=True, help="folder of PDF/DOCX/TXT resumes")
    ap.add_argument("--job", type=Path, required=True, help="job description (PDF, DOCX or TXT)")
    ap.add_argument("--out", type=Path, default=Path("output/ranking.csv"))
    for key, value in DEFAULT_WEIGHTS.items():
        ap.add_argument(f"--w-{key}", type=float, default=value, help=f"default {value}")
    args = ap.parse_args(argv)

    weights = {k: getattr(args, f"w_{k}") for k in DEFAULT_WEIGHTS}
    if min(weights.values()) < 0 or not any(weights.values()):
        ap.error("weights must be zero or more, and not all zero")
    if not args.resumes.is_dir():
        ap.error(f"not a folder: {args.resumes}")
    files = [(p.name, p.read_bytes()) for p in sorted(args.resumes.iterdir())
             if p.suffix.lower() in SUPPORTED]
    if not files:
        ap.error("no PDF, DOCX or TXT resumes found")
    try:
        job_text = extract_text(args.job.name, args.job.read_bytes())
    except (OSError, ResumeError) as exc:
        ap.error(f"job description: {exc}")

    _, candidates, errors = rank_resumes(files, job_text, weights)
    for name, message in errors:
        print(f"Skipped {name}: {message}", file=sys.stderr)
    if not candidates:
        return 1

    print(f"\n{'#':<3}{'Candidate':<22}{'Score':>6}{'TF-IDF':>8}{'Years':>7}  Top skills")
    for c in candidates:
        print(f"{c.rank:<3}{c.name[:21]:<22}{c.score:>6}{c.similarity:>8.3f}{c.years:>7g}  "
              f"{', '.join(c.top_skills[:4])}")
    print()
    for c in candidates:
        print(c.summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_dataframe(candidates).to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
