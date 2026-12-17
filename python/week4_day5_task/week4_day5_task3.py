import json
import time
import logging
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

import week4_day5_task2 as task2

logging.basicConfig(level=logging.INFO)

app = task2.app
client = TestClient(app)

RESUME_FOLDER = Path("resumes")

GOLDEN_SET = {
    "resume_01.pdf": ["Python", "SQL", "Communication"],
    "resume_02.pdf": ["Python", "Machine Learning", "Pandas", "NumPy"],
    "resume_03.pdf": ["Python", "SQL", "MySQL", "Communication"],
    "resume_04.txt": ["Python", "SQL", "Communication"],
    "resume_05.txt": ["Python", "SQL", "MySQL", "Communication"],
    "resume_06.txt": ["Python", "Machine Learning", "Deep Learning"],
    "resume_07.txt": ["Python", "SQL", "Data Analysis", "Communication"],
    "resume_08.txt": ["Python", "SQL"]
}

def parse_json_response(response_text):
    response_text = response_text.strip()

    response_text = response_text.replace(
        "```json", ""
    )

    response_text = response_text.replace(
        "```", ""
    )

    response_text = response_text.strip()

    decoder = json.JSONDecoder()

    for position, character in enumerate(response_text):

        if character == "{":

            try:
                result, end_position = decoder.raw_decode(
                    response_text[position:]
                )

                return result

            except json.JSONDecodeError:
                continue

    raise ValueError(
        "Gemini response did not contain valid JSON"
    )

def create_mock_response(result):

    response = MagicMock()

    response.text = json.dumps(result)

    response.usage_metadata.prompt_token_count = 100

    response.usage_metadata.candidates_token_count = 50

    return response

def create_test_result():

    return {
        "candidate_name": "Test Candidate",
        "score": 80,
        "matched_skills": ["Python", "SQL"],
        "missing_skills": ["Machine Learning"],
        "reasoning": "Skills match the job description"
    }

def test_success():

    mock_response = create_mock_response(
        create_test_result()
    )

    with patch.object(
        task2.client.models,
        "count_tokens"
    ) as mock_count, patch.object(
        task2.client.models,
        "generate_content",
        return_value=mock_response
    ):

        mock_count.return_value.total_tokens = 100

        response = client.post(
            "/analyze",
            data={
                "job_description": "Python developer",
                "resume_text": "Python SQL developer"
            }
        )

    assert response.status_code == 200

    assert response.json()["candidate_name"] == "Test Candidate"

    assert response.json()["score"] == 80

    assert "token_usage" in response.json()

    print("SUCCESS TEST PASSED")


def test_invalid_json_then_success():

    invalid_response = MagicMock()

    invalid_response.text = "This is not JSON"

    valid_response = create_mock_response(
        create_test_result()
    )

    with patch.object(
        task2.client.models,
        "count_tokens"
    ) as mock_count, patch.object(
        task2.client.models,
        "generate_content",
        side_effect=[
            invalid_response,
            valid_response
        ]
    ):

        mock_count.return_value.total_tokens = 100

        with patch("time.sleep"):

            response = client.post(
                "/analyze",
                data={
                    "job_description": "Python developer",
                    "resume_text": "Python SQL developer"
                }
            )

    assert response.status_code == 200

    assert response.json()["candidate_name"] == "Test Candidate"

    print("INVALID JSON RETRY TEST PASSED")


def test_empty_file():

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "empty.txt",
                b"",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400

    print("EMPTY FILE TEST PASSED")


def test_wrong_file_type():

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "resume.jpg",
                b"fake image",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 415

    print("WRONG FILE TYPE TEST PASSED")

def calculate_precision_recall(expected, extracted):

    expected = set(
        skill.lower() for skill in expected
    )

    extracted = set(
        skill.lower() for skill in extracted
    )

    correct = expected.intersection(extracted)

    if extracted:
        precision = len(correct) / len(extracted)
    else:
        precision = 0

    if expected:
        recall = len(correct) / len(expected)
    else:
        recall = 0

    return precision, recall

def create_prompt(resume_text, improved=False):

    if improved:

        instruction = """
You are an accurate resume skill extraction system.

Extract only skills clearly mentioned or supported
by the resume.

Do not invent skills.
Do not assume a skill from a job title.
Include technical and professional skills.

Return only valid JSON.
"""

    else:

        instruction = """
Read the resume and identify the candidate's skills.

Return only valid JSON.
"""

    prompt = f"""
{instruction}

Resume:
{resume_text}

Return a JSON object with these keys:

candidate_name
score
matched_skills
missing_skills
reasoning

The score must be a number between 0 and 100.
matched_skills and missing_skills must be lists.
"""

    return prompt

def analyze_resume_text(resume_text, improved=False):

    if task2.client is None:

        raise RuntimeError(
            "GEMINI_API_KEY is not configured"
        )

    prompt = create_prompt(
        resume_text,
        improved
    )

    response = task2.client.models.generate_content(
        model=task2.MODEL_NAME,
        contents=prompt,
        config=task2.types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    return parse_json_response(response.text)

def run_golden_evaluation():

    print("\nGOLDEN SET EVALUATION")

    total_precision = 0
    total_recall = 0

    successful = 0

    scores_run1 = {}
    scores_run2 = {}

    for filename, expected_skills in GOLDEN_SET.items():

        file_path = RESUME_FOLDER / filename

        if not file_path.exists():

            print(f"File not found: {filename}")

            continue

        try:

            resume_content = task2.read_resume(
                file_path.read_bytes(),
                file_path.suffix.lower()
            )

            print(f"\nEvaluating {filename}")

            result1 = analyze_resume_text(
                resume_content,
                improved=True
            )

            extracted_skills = result1.get(
                "matched_skills",
                []
            )

            precision, recall = calculate_precision_recall(
                expected_skills,
                extracted_skills
            )

            total_precision += precision
            total_recall += recall

            successful += 1

            scores_run1[filename] = result1.get(
                "score",
                0
            )

            print(
                f"Precision: {precision:.2f}"
            )

            print(
                f"Recall: {recall:.2f}"
            )

            time.sleep(6)

            result2 = analyze_resume_text(
                resume_content,
                improved=True
            )

            scores_run2[filename] = result2.get(
                "score",
                0
            )

            time.sleep(6)

        except Exception as error:

            print(
                f"{filename} evaluation failed: {error}"
            )

            time.sleep(6)

    if successful == 0:

        print(
            "\nNo resumes were successfully evaluated."
        )

        return

    average_precision = (
        total_precision / successful
    )

    average_recall = (
        total_recall / successful
    )

    score_differences = []

    for filename in scores_run1:

        if filename in scores_run2:

            difference = abs(
                scores_run1[filename]
                - scores_run2[filename]
            )

            score_differences.append(
                difference
            )

    if score_differences:

        average_score_difference = (
            sum(score_differences)
            / len(score_differences)
        )

    else:

        average_score_difference = 0

    print("\nEVALUATION REPORT")

    print(
        f"Successful resumes: {successful}"
    )

    print(
        f"Average precision: {average_precision:.2f}"
    )

    print(
        f"Average recall: {average_recall:.2f}"
    )

    print(
        "Average score difference between two runs:",
        round(average_score_difference, 2)
    )

def compare_prompts():

    print("\nPROMPT IMPROVEMENT TEST")

    filename = "resume_01.pdf"

    file_path = RESUME_FOLDER / filename

    if not file_path.exists():

        print(
            f"Resume not found: {filename}"
        )

        return

    try:

        resume_content = task2.read_resume(
            file_path.read_bytes(),
            file_path.suffix.lower()
        )

        print(
            "Running original prompt..."
        )

        original_result = analyze_resume_text(
            resume_content,
            improved=False
        )

        time.sleep(6)

        print(
            "Running improved prompt..."
        )

        improved_result = analyze_resume_text(
            resume_content,
            improved=True
        )

        original_skills = original_result.get(
            "matched_skills",
            []
        )

        improved_skills = improved_result.get(
            "matched_skills",
            []
        )

        expected_skills = GOLDEN_SET[filename]

        original_precision, original_recall = (
            calculate_precision_recall(
                expected_skills,
                original_skills
            )
        )

        improved_precision, improved_recall = (
            calculate_precision_recall(
                expected_skills,
                improved_skills
            )
        )

        print("\nPROMPT COMPARISON")
        print("----------------")

        print(
            f"Original precision: {original_precision:.2f}"
        )

        print(
            f"Original recall: {original_recall:.2f}"
        )

        print(
            f"Improved precision: {improved_precision:.2f}"
        )

        print(
            f"Improved recall: {improved_recall:.2f}"
        )

        print("\nOriginal skills:")
        print(original_skills)

        print("\nImproved skills:")
        print(improved_skills)

        if (
            improved_precision > original_precision
            or improved_recall > original_recall
        ):

            print(
                "\nPrompt improvement observed."
            )

        else:

            print(
                "\nNo improvement observed in this sample."
            )

            print(
                "Further prompt tuning is needed."
            )

    except Exception as error:

        print(
            f"Prompt comparison failed: {error}"
        )

def run_coverage():

    print("\nTEST COVERAGE")
    print("=============")

    pytest.main([
        __file__,
        "-v",
        "--cov=week4_day5_task2",
        "--cov-report=term-missing"
    ])

if __name__ == "__main__":

    print("WEEK 4 DAY 5 TASK 3")
    print("===================")

    print("\nRunning API tests...")

    pytest.main([
        __file__,
        "-v",
        "--tb=short"
    ])

    print("\nStarting Golden Set Evaluation...")

    run_golden_evaluation()

    print("\nStarting Prompt Comparison...")

    compare_prompts()

    print("\nGenerating Coverage Report...")

    run_coverage()

    print("\nTASK 3 COMPLETED")