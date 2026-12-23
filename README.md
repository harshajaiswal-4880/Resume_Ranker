# Resume Ranker

Parses PDF, DOCX and TXT resumes, extracts skills, education and experience, and ranks candidates against a job description.

Sample roles: Data Scientist, Backend Engineer, Frontend Developer, AI Engineer, ML Engineer and Gen AI
Engineer. To add a role, put a job description in `samples/jobs/` and any new keywords in `data/skills.json`.

## Setup

    pip install -r requirements.txt
    python -m nltk.downloader stopwords wordnet

Python 3.10 or newer.

## Run

    streamlit run app.py
    python cli.py --resumes samples/resumes --job samples/jobs/data_scientist.txt --out output/ranking.csv
    python -m pytest

## Pipeline

1. `ranker/parser.py`: PyPDF2, python-docx or plain decoding extracts text. Unreadable files are reported and skipped.
2. `ranker/extract.py`: splits sections by heading, finds name/email/phone, matches skills, estimates years.
3. `ranker/preprocess.py`: NLTK tokenization, stop word removal, lemmatization.
4. `ranker/scoring.py`: TF-IDF, cosine similarity, skill coverage, final score.
5. `ranker/pipeline.py`: ranks and writes the summaries.

## Scoring algorithm

    score = 100 x (0.40 x similarity + 0.45 x skill match + 0.15 x experience)

**Similarity.** The job description and each resume become TF-IDF vectors over unigrams and bigrams.
Term frequency is dampened (1 + log tf), and inverse document frequency (scikit-learn's smoothed form)
gives less weight to terms found in many of the documents. The result is the cosine of the angle
between the job vector and the resume vector (0 to 1). The header (name, contacts) and the
achievements/interests/languages sections are left out.

**Skill match.** Skills come from `data/skills.json` (name plus aliases).

    skill match = (required found + 0.5 x preferred found) / (required listed + 0.5 x preferred listed)

Skills under a "Preferred", "Nice to have", "Good to have", "Bonus" or "Desirable" heading are preferred.
All others in the job description are required.

**Experience.** min(candidate years / required years, 1). Years come from date ranges in the experience
section, with overlaps counted once. Without date ranges, a phrase such as "5 years of experience" is used.

If the job states no years (or no known skills), that part is dropped and the other weights are rescaled.
Ties are broken by similarity, then file name.

For ranking by similarity alone: `--w-skills 0 --w-experience 0`.

### Reading the scores

- Raw TF-IDF cosine values are low (0.3 is a strong match here), so compare candidates, not against 100.
- IDF is computed from the current batch, so adding or removing resumes can change similarity values.
- Experience is total work time, not time in a relevant role. An unrelated candidate with enough years
  still gets up to 15 points.
- A skill counts if it is mentioned at all, so "no AWS experience" counts as AWS.

## Report columns

rank, name, match_score, tfidf_similarity, skill_match_pct, years_experience, top_skills (job skills
first, then most mentioned), missing_required_skills, education, email, phone, file, summary.

## Limitations

- "AI" here means classical NLP and TF-IDF. It does not understand synonyms beyond the alias list.
- Skill extraction uses keyword matching, not NER. Edit `data/skills.json` for your domain.
- Old `.doc` files are not supported; save them as DOCX. Page footers are not read.
- "X or Y" in a job description counts as both being required.
- Scanned PDFs need OCR. Multi-column layouts may extract in the wrong order.
- Unusual section headings and date formats (such as 03/2021) are not recognised. English only.
- Education is reported but not scored.
- PyPDF2 is deprecated; `pypdf` is its maintained successor and a near drop-in replacement.

## Responsible use

Use this to order a reading queue, not to reject people automatically. Keyword matching favours
resumes that repeat the job's wording. Excluding names from similarity does not make the tool unbiased.
Check your local rules on automated hiring tools and handle resume data as personal data.
The sample people are fictional.
