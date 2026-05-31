import os
from pathlib import Path
from pypdf import PdfReader
from pydantic_ai import Agent
from dotenv import load_dotenv

load_dotenv()

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

agent = Agent("google:gemini-3.5-flash")

def test():
    cv_path = Path("data/cv_1_erik_lindstrom.pdf")
    print(f"Lasern: {cv_path.name}")
    
    text = read_pdf(str(cv_path))
    print(f"Text utplockad: {len(text)} tecken")
    print(f"Forsta 200 tecken:\n{text[:200]}\n")

    print("Skickar till Gemini...")
    result = agent.run_sync(f"Summera det har CV:t pa en mening:\n\n{text}")
    print(f"Gemini svarar: {result.output}")

if __name__ == "__main__":
    test()