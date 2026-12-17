import os
import json
import re
from pathlib import Path

import pymupdf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from dotenv import load_dotenv
from google import genai
from google.genai import types


# Load API key from .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-3.5-flash-lite"

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None


app = FastAPI(title="AI Resume Analyzer API")

MAX_FILE_SIZE = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = [".pdf", ".txt"]

INPUT_COST = 0.30
OUTPUT_COST = 2.50


# Clean resume text
def clean_text(text):
    lines = text.splitlines()
    cleaned_lines = []
    seen_lines = set()

    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()

        if line == "":
            continue

        if line not in seen_lines:
            cleaned_lines.append(line)
            seen_lines.add(line)

    return "\n".join(cleaned_lines)


# Read PDF or TXT resume
def read_resume(file_content, extension):
    try:
        if extension == ".pdf":
            document = pymupdf.open(
                stream=file_content,
                filetype="pdf"
            )

            text = ""

            for page in document:
                text += page.get_text()

            document.close()

        elif extension == ".txt":
            text = file_content.decode("utf-8")

        else:
            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are allowed"
            )

        text = clean_text(text)

        if text == "":
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the resume"
            )

        return text

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the resume file"
        )


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "AI Resume Analyzer API is running"
    }


# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# Resume analysis endpoint
@app.post("/analyze")
async def analyze_resume(
    job_description: str = Form(...),
    resume_file: UploadFile = File(None),
    resume_text: str = Form(None)
):

    if client is None:
        raise HTTPException(
            status_code=500,
            detail="API key is not configured"
        )

    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty"
        )

    if resume_file is not None and resume_text and resume_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Provide either a file or resume text, not both"
        )

    # Read uploaded resume file
    if resume_file is not None:

        extension = Path(resume_file.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are allowed"
            )

        file_content = await resume_file.read()

        if len(file_content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Resume file is too large"
            )

        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Resume file is empty"
            )

        resume_content = read_resume(file_content, extension)

    # Read resume text
    elif resume_text and resume_text.strip():

        if len(resume_text.encode("utf-8")) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Resume text is too large"
            )

        resume_content = clean_text(resume_text)

    else:
        raise HTTPException(
            status_code=400,
            detail="Please upload a resume or provide resume text"
        )

    # Create prompt
    prompt = f"""
    You are an AI Resume Analyzer.

    Compare the resume with the job description.

    Resume:
    {resume_content}

    Job Description:
    {job_description}

    Analyse the resume and return:

    1. Candidate name
    2. Resume score out of 100
    3. Matched skills
    4. Missing skills
    5. Reasoning for the score

    Return the result in valid JSON format using these keys:

    candidate_name
    score
    matched_skills
    missing_skills
    reasoning
    """

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        result = json.loads(response.text)

        usage = response.usage_metadata

        input_tokens = usage.prompt_token_count or 0
        output_tokens = usage.candidates_token_count or 0
        total_tokens = input_tokens + output_tokens

        estimated_cost = (
            (input_tokens / 1000000) * INPUT_COST
            + (output_tokens / 1000000) * OUTPUT_COST
        )

        return {
            **result,
            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens
            },
            "estimated_cost_usd": round(estimated_cost, 8)
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an invalid JSON response"
        )

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Resume analysis failed"
        )