from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import shutil
import mlflow
from dotenv import load_dotenv
from matcher import extract_cv, extract_job, match_cv_to_job, PROMPT_VERSION, MODEL_NAME
load_dotenv()
mlflow.set_tracking_uri("mlruns")

app = FastAPI(title="CV Matcher API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.get("/")
def root():
    return {"status": "ok", "message": "CV Matcher API running"}


@app.post("/match")
async def match(
    job_ad: UploadFile = File(...),
    cvs: list[UploadFile] = File(...)
):
    # Spara uppladdade filer
    job_path = UPLOAD_DIR / job_ad.filename
    with open(job_path, "wb") as f:
        shutil.copyfileobj(job_ad.file, f)

    cv_paths = []
    for cv in cvs:
        cv_path = UPLOAD_DIR / cv.filename
        with open(cv_path, "wb") as f:
            shutil.copyfileobj(cv.file, f)
        cv_paths.append(cv_path)

    # Kör matchningen med MLflow-loggning
    with mlflow.start_run():
        mlflow.log_param("prompt_version", PROMPT_VERSION)
        mlflow.log_param("model", MODEL_NAME)

        job = extract_job(str(job_path))
        results = []
        for cv_path in sorted(cv_paths):
            cv = extract_cv(str(cv_path))
            match_result = match_cv_to_job(cv, job)
            results.append(match_result)

        results.sort(key=lambda x: x.score, reverse=True)

        for r in results:
            mlflow.log_metric(f"score_{r.candidate_name.split()[0].lower()}", r.score)

    return {
        "job_title": job.title,
        "ranking": [r.model_dump() for r in results]
    }