from pydantic import BaseModel
from pydantic_ai import Agent
from pypdf import PdfReader
from dotenv import load_dotenv
load_dotenv()


# Denna klass definierar exakt vad vi vill plocka ut ur varje CV
class CVProfile(BaseModel):
    name: str
    years_of_experience: int
    skills: list[str]
    education: str
    current_role: str
    summary: str


def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()


agent = Agent(
    "google:gemini-3.5-flash",
    output_type=CVProfile,  # Gemini tvingas svara i CVProfile-formatet
    system_prompt=(
        "You are an expert CV analyzer. "
        "Extract structured information from the CV text provided. "
        "Be precise and concise."
    ),
)


def extract_cv(pdf_path: str) -> CVProfile:
    text = read_pdf(pdf_path)
    result = agent.run_sync(
        f"Extract the structured profile from this CV:\n\n{text}"
    )
    return result.output


if __name__ == "__main__":
    profile = extract_cv("data/cv_1_erik_lindstrom.pdf")
    print(f"Namn: {profile.name}")
    print(f"Erfarenhet: {profile.years_of_experience} ar")
    print(f"Roll: {profile.current_role}")
    print(f"Utbildning: {profile.education}")
    print(f"Skills: {', '.join(profile.skills)}")
    print(f"Summering: {profile.summary}")