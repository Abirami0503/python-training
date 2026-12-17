import os
import json
import asyncio
import logging
from io import BytesIO
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=api_key)

app = FastAPI(title="AI Resume Analyzer Batch API")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

semaphore = asyncio.Semaphore(2)

MAX_FILE_SIZE = 5 * 1024 * 1024

def extract_text(file_name, content):

    if file_name.lower().endswith(".txt"):
        return content.decode("utf-8", errors="ignore")

    if file_name.lower().endswith(".pdf"):
        pdf = PdfReader(BytesIO(content))
        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        return text

    raise ValueError("Only PDF and TXT files are allowed")

def analyze_resume(resume_text, job_description):

    prompt = f"""
    Analyze the resume according to the job description.

    Resume:
    {resume_text}

    Job Description:
    {job_description}

    Return only valid JSON:
    {{
        "candidate_name": "Candidate name",
        "score": 78,
        "matched_skills": ["Python", "SQL"],
        "missing_skills": ["Machine Learning"],
        "reasoning": "Short explanation"
    }}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    return json.loads(response.text)

@app.post("/analyze-batch")
async def analyze_batch(
    job_description: str = Form(...),
    resume1: UploadFile = File(...),
    resume2: Optional[UploadFile] = File(None),
    resume3: Optional[UploadFile] = File(None)
):

    request_id = "batch-" + os.urandom(4).hex()

    resumes = [resume1, resume2, resume3]
    resumes = [file for file in resumes if file is not None]

    logger.info("Batch request started: %s", request_id)

    async def process_resume(file):

        try:
            content = await file.read()

            if len(content) > MAX_FILE_SIZE:
                return {
                    "resume": file.filename,
                    "error": "File size exceeds 5 MB"
                }

            resume_text = extract_text(file.filename, content)

            if not resume_text.strip():
                return {
                    "resume": file.filename,
                    "error": "Resume has no readable text"
                }

            async with semaphore:

                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        analyze_resume,
                        resume_text,
                        job_description
                    ),
                    timeout=60
                )

            return {
                "resume": file.filename,
                "analysis": result
            }

        except asyncio.TimeoutError:

            return {
                "resume": file.filename,
                "error": "Analysis timed out. Please try again."
            }

        except Exception as error:

            logger.error(
                "Request %s failed for %s: %s",
                request_id,
                file.filename,
                str(error)
            )

            return {
                "resume": file.filename,
                "error": "Could not analyze this resume."
            }

    results = await asyncio.gather(
        *[process_resume(file) for file in resumes]
    )

    return {
        "request_id": request_id,
        "total_resumes": len(resumes),
        "concurrency_limit": 2,
        "results": results
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)