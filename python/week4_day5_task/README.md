AI Resume Analyzer

1. Purpose

The AI Resume Analyzer uses a Large Language Model (LLM) to analyze resumes against a job description. It extracts candidate details, identifies matching and missing skills, calculates a matching score, and provides reasoning.

2. Architecture

1. User uploads a resume and enters a job description.
2. FastAPI receives and validates the input.
3. Resume text is extracted from the uploaded file.
4. Resume content and job description are sent to Gemini.
5. Gemini analyzes the resume and returns structured JSON.
6. The API displays candidate details, score, matched skills, missing skills, reasoning, token usage, and estimated cost.

3. Technologies

- Python
- FastAPI
- Google Gemini API
- PyMuPDF
- pytest
- python-dotenv

4. Setup

Install Python and create a virtual environment.

python -m venv venv

Activate it in Windows PowerShell:

.\venv\Scripts\Activate.ps1

Install required packages:

pip install fastapi uvicorn python-dotenv google-genai pymupdf pytest pytest-cov

5. Environment Configuration

Create a ".env" file and add your Gemini API key:

GEMINI_API_KEY=your_gemini_api_key

Never upload the actual API key to GitHub.

6. Run the Application

Start the API:

uvicorn week4_day5_task2:app --reload

Open the API documentation:

http://127.0.0.1:8000/docs

7. Example API Request

curl -X POST "http://127.0.0.1:8000/analyze" -F "resume_file=@resumes/resume_01.pdf" -F "job_description=Python Developer with Python and SQL skills"

8. Features

- PDF and TXT resume support
- Resume and job description analysis
- Candidate name extraction
- Matching and missing skills
- Resume matching score
- Reasoning
- Input validation
- Structured JSON output
- Error handling and retries
- Token usage and estimated cost

9. Limitations

- AI may produce incorrect or incomplete results.
- Skills can be missed or misidentified.
- Matching scores are estimates.
- Different resume formats can affect extraction.
- API availability and network connectivity are required.
- Results should not be used as the sole basis for hiring decisions.

10. Fairness Note

The application should assess candidates using job-related skills and experience. It should not make decisions based on protected or personal characteristics. Results should be reviewed by a human to identify possible unfairness. The tool supports resume screening but does not replace human judgment.

11. Testing and Evaluation

The project uses pytest, FastAPI TestClient, and mocked LLM responses to test successful analysis, invalid JSON retry, empty resume input, and unsupported file types.

Eight resumes are used as a golden set to evaluate skill extraction precision and recall. Test coverage is checked using pytest-cov.

12. Future Improvements

- Improve skill extraction accuracy
- Increase test coverage
- Improve prompt reliability
- Expand fairness evaluation
- Improve error handling

13. Project Structure

week4_day5_task2_secondhalf/
│
├── week4_day5_task1.py
├── week4_day5_task2.py
├── week4_day5_task3.py
├── week4_day5_bonus.py
├── README.md
├── .env.example
├── resumes/
│   ├── resume_01.pdf
│   ├── resume_02.pdf
│   ├── resume_03.pdf
│   ├── resume_04.txt
│   ├── resume_05.txt
│   ├── resume_06.txt
│   ├── resume_07.txt
│   └── resume_08.txt
└── screenshots/
    ├── task2_api_docs.png
    ├── task2_success.png
    └── task2_failure.png

14. Running Tests

Run the tests from the project folder:

pytest week4_day5_task3.py -v

Check test coverage:

pytest week4_day5_task3.py --cov=week4_day5_task2 --cov-report=term-missing

15. Environment File

Copy ".env.example" to ".env" and add your own Gemini API key.

Never commit ".env" or share your API key.