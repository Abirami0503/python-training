import os
import json
import re
import time
import uuid
import logging
from pathlib import Path

import pymupdf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from dotenv import load_dotenv
from google import genai
from google.genai import types


# Basic logging
logging.basicConfig(level=logging.INFO)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-3.5-flash-lite"

if api_key:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=30000)
    )
else:
    client = None


app = FastAPI(title="AI Resume Analyzer API")

MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_TOKENS = 10000

ALLOWED_EXTENSIONS = [".pdf", ".txt"]

INPUT_COST = 0.30
OUTPUT_COST = 2.50


# Clean resume text
def clean_text(text):
    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# Read PDF or TXT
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

        if not text:
            raise HTTPException(
                status_code=400,
                detail="No readable text found"
            )

        return text

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read resume file"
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


# Analyze resume
@app.post("/analyze")
async def analyze_resume(
    job_description: str = Form(...),
    resume_file: UploadFile = File(None),
    resume_text: str = Form(None)
):

    request_id = str(uuid.uuid4())[:8]

    logging.info(f"Request ID: {request_id}")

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

    # Read uploaded file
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

    # Read direct text
    elif resume_text and resume_text.strip():

        resume_content = clean_text(resume_text)

    else:
        raise HTTPException(
            status_code=400,
            detail="Please upload a resume or provide resume text"
        )

    # Check token limit
    try:
        token_result = client.models.count_tokens(
            model=MODEL_NAME,
            contents=resume_content
        )

        if token_result.total_tokens > MAX_TOKENS:
            raise HTTPException(
                status_code=413,
                detail="Resume exceeds the token limit"
            )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Unable to check resume token limit"
        )

    # Create prompt
    prompt = f"""
    You are an AI Resume Analyzer.

    Compare the resume with the job description.

    Resume:
    {resume_content}

    Job Description:
    {job_description}

    Return valid JSON with these keys:

    candidate_name
    score
    matched_skills
    missing_skills
    reasoning
    """

    # LLM call with retry
    for attempt in range(3):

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

            break

        except Exception as error:

            logging.warning(
                f"Request {request_id}: Attempt {attempt + 1} failed"
            )

            if attempt < 2:
                time.sleep(1)
                continue

            error_name = type(error).__name__.lower()
            error_message = str(error).lower()

            if isinstance(error, json.JSONDecodeError):
                raise HTTPException(
                    status_code=502,
                    detail="Gemini returned invalid JSON"
                )

            if "timeout" in error_name or "timeout" in error_message:
                raise HTTPException(
                    status_code=503,
                    detail="Gemini request timed out. Please try again"
                )

            if (
                "429" in error_message
                or "resource_exhausted" in error_message
            ):
                raise HTTPException(
                    status_code=503,
                    detail="Rate limit reached. Please try again later"
                )

            raise HTTPException(
                status_code=502,
                detail="Resume analysis failed after retries"
            )

    input_tokens = usage.prompt_token_count or 0
    output_tokens = usage.candidates_token_count or 0

    total_tokens = input_tokens + output_tokens

    estimated_cost = (
        (input_tokens / 1000000) * INPUT_COST
        + (output_tokens / 1000000) * OUTPUT_COST
    )

    logging.info(f"Request {request_id}: Analysis completed")

    return {
        **result,
        "token_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens
        },
        "estimated_cost_usd": round(estimated_cost, 8)
    }