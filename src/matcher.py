import time
import mlflow
from pathlib import Path
from pydantic import BaseModel
from pydantic_ai import Agent
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()
mlflow.set_tracking_uri("mlruns")
# --- Prompt-versionering ---
# Byt PROMPT_VERSION varje gång du andrar en system_prompt
# Da kan du jamfora olika versioner i MLflow UI
PROMPT_VERSION = "v1"
MODEL_NAME = "google:gemini-3.5-flash"

# Ground truth - vi vet ratt svar for var testdata
# Anvands for att mata evaluation-metriken
GROUND_TRUTH_RANKING = ["Erik Lindstrom", "Sara Karlsson", "Ahmed Hassan"]

# --- Datamodeller ---
class CVProfile(BaseModel):
    name: str
    years_of_experience: int
    skills: list[str]
    education: str
    current_role: str
    summary: str

class JobRequirements(BaseModel):
    title: str
    required_skills: list[str]
    min_years_experience: int
    nice_to_have: list[str]
    summary: str

class MatchResult(BaseModel):
    candidate_name: str
    score: int
    matching_skills: list[str]
    missing_skills: list[str]
    explanation: str

# --- Prompts som namngivna konstanter (enklare att versionera) ---
CV_SYSTEM_PROMPT = (
    "You are an expert CV analyzer. "
    "Extract structured information from the CV text provided. "
    "Be precise and concise."
)

JOB_SYSTEM_PROMPT = (
    "You are an expert job ad analyzer. "
    "Extract structured requirements from the job ad."
)

MATCH_SYSTEM_PROMPT = (
    "You are an expert recruiter. Given a candidate profile and job requirements, "
    "score the match from 0-100 and explain why."
)

# --- Agenter ---
def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

cv_agent = Agent(MODEL_NAME, output_type=CVProfile, system_prompt=CV_SYSTEM_PROMPT)
job_agent = Agent(MODEL_NAME, output_type=JobRequirements, system_prompt=JOB_SYSTEM_PROMPT)
match_agent = Agent(MODEL_NAME, output_type=MatchResult, system_prompt=MATCH_SYSTEM_PROMPT)

def extract_cv(pdf_path: str) -> CVProfile:
    text = read_pdf(pdf_path)
    return cv_agent.run_sync(f"Extract the structured profile:\n\n{text}").output

def extract_job(pdf_path: str) -> JobRequirements:
    text = read_pdf(pdf_path)
    return job_agent.run_sync(f"Extract the job requirements:\n\n{text}").output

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
    return match_agent.run_sync(prompt).output


if __name__ == "__main__":
    mlflow.set_experiment("cv-matching")

    with mlflow.start_run():
        # Logga vilken version av prompts och modell vi anvander
        mlflow.log_param("prompt_version", PROMPT_VERSION)
        mlflow.log_param("model", MODEL_NAME)
        mlflow.log_param("cv_system_prompt", CV_SYSTEM_PROMPT)
        mlflow.log_param("match_system_prompt", MATCH_SYSTEM_PROMPT)

        # Kora matchningen
        print("Analyserar jobbannonsen...")
        job = extract_job("data/job_ad_mlops_engineer.pdf")
        print(f"Jobb: {job.title}\n")
        time.sleep(13)

        results = []
        cv_paths = sorted(Path("data").glob("cv_*.pdf"))
        for cv_path in cv_paths:
            print(f"Analyserar {cv_path.name}...")
            cv = extract_cv(str(cv_path))
            time.sleep(13)
            match = match_cv_to_job(cv, job)
            time.sleep(13)
            results.append(match)

        results.sort(key=lambda x: x.score, reverse=True)

        # Logga scores per kandidat
        for r in results:
            first_name = r.candidate_name.split()[0].lower()
            mlflow.log_metric(f"score_{first_name}", r.score)

        # Evaluation: hur manga hamnar pa ratt plats?
        predicted_ranking = [r.candidate_name for r in results]
        correct_positions = sum(
            1 for i, name in enumerate(predicted_ranking)
            if i < len(GROUND_TRUTH_RANKING) and name == GROUND_TRUTH_RANKING[i]
        )
        top1_correct = 1.0 if predicted_ranking[0] == GROUND_TRUTH_RANKING[0] else 0.0
        ranking_score = correct_positions / len(GROUND_TRUTH_RANKING)

        mlflow.log_metric("top1_accuracy", top1_correct)
        mlflow.log_metric("ranking_score", ranking_score)

        # Skriv ut resultat
        print("\n=== RANKING ===")
        for i, r in enumerate(results, 1):
            print(f"\n#{i} {r.candidate_name} — {r.score}/100")
            print(f"   Matchande: {', '.join(r.matching_skills)}")
            print(f"   Saknar: {', '.join(r.missing_skills)}")
            print(f"   {r.explanation}")

        print(f"\n=== EVALUATION ===")
        print(f"Top-1 accuracy: {top1_correct}")
        print(f"Ranking score: {ranking_score:.2f} ({correct_positions}/{len(GROUND_TRUTH_RANKING)} ratt)")
        print(f"\nKolla MLflow UI: uv run mlflow ui")