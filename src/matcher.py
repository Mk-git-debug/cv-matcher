import time
from pathlib import Path
from pydantic import BaseModel
from pydantic_ai import Agent
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()


# CV-profil (samma som i extractor.py)
class CVProfile(BaseModel):
    name: str
    years_of_experience: int
    skills: list[str]
    education: str
    current_role: str
    summary: str


# Jobbannonsens krav
class JobRequirements(BaseModel):
    title: str
    required_skills: list[str]
    min_years_experience: int
    nice_to_have: list[str]
    summary: str


# Matchningsresultat for ett CV
class MatchResult(BaseModel):
    candidate_name: str
    score: int  # 0-100
    matching_skills: list[str]
    missing_skills: list[str]
    explanation: str


def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()


cv_agent = Agent(
    "google:gemini-3.5-flash",
    output_type=CVProfile,
    system_prompt="You are an expert CV analyzer. Extract structured information from the CV text.",
)

job_agent = Agent(
    "google:gemini-3.5-flash",
    output_type=JobRequirements,
    system_prompt="You are an expert job ad analyzer. Extract structured requirements from the job ad.",
)

match_agent = Agent(
    "google:gemini-3.5-flash",
    output_type=MatchResult,
    system_prompt=(
        "You are an expert recruiter. Given a candidate profile and job requirements, "
        "score the match from 0-100 and explain why."
    ),
)


def extract_cv(pdf_path: str) -> CVProfile:
    text = read_pdf(pdf_path)
    result = cv_agent.run_sync(f"Extract the structured profile:\n\n{text}")
    return result.output


def extract_job(pdf_path: str) -> JobRequirements:
    text = read_pdf(pdf_path)
    result = job_agent.run_sync(f"Extract the job requirements:\n\n{text}")
    return result.output


def match_cv_to_job(cv: CVProfile, job: JobRequirements) -> MatchResult:
    prompt = f"""
Candidate:
- Name: {cv.name}
- Years of experience: {cv.years_of_experience}
- Skills: {', '.join(cv.skills)}
- Role: {cv.current_role}
- Education: {cv.education}

Job: {job.title}
- Required skills: {', '.join(job.required_skills)}
- Min experience: {job.min_years_experience} years
- Nice to have: {', '.join(job.nice_to_have)}

Score this candidate and explain the match.
"""
    result = match_agent.run_sync(prompt)
    return result.output


if __name__ == "__main__":
    cv_paths = sorted(Path("data").glob("cv_*.pdf"))
    job_path = "data/job_ad_mlops_engineer.pdf"

    print("Analyserar jobbannonsen...")
    job = extract_job(job_path)
    print(f"Jobb: {job.title} | Krav: {job.min_years_experience}+ ar\n")
    time.sleep(13)

    results = []
    for cv_path in cv_paths:
        print(f"Analyserar {cv_path.name}...")
        cv = extract_cv(str(cv_path))
        time.sleep(13)
        match = match_cv_to_job(cv, job)
        time.sleep(13)
        results.append(match)

    results.sort(key=lambda x: x.score, reverse=True)

    print("\n=== RANKING ===")
    for i, r in enumerate(results, 1):
        print(f"\n#{i} {r.candidate_name} — {r.score}/100")
        print(f"   Matchande skills: {', '.join(r.matching_skills)}")
        print(f"   Saknar: {', '.join(r.missing_skills)}")
        print(f"   {r.explanation}")