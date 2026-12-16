import json
from pydantic import BaseModel, ValidationError

print("PROMPT ENGINEERING TOOLKIT")

# 1. GOLDEN TICKETS

tickets = [
    "Billing", "Technical", "Account", "Billing", "Technical",
    "Account", "Billing", "Technical", "Account", "Billing",
    "Technical", "Account", "Billing", "Technical", "Account"
]
  
version1 = [
    "Billing", "Technical", "Billing", "Billing", "Technical",
    "Account", "Technical", "Technical", "Account", "Billing",
    "Billing", "Account", "Billing", "Account", "Technical"
]

version2 = [
    "Billing", "Technical", "Account", "Billing", "Technical",
    "Account", "Billing", "Technical", "Account", "Billing",
    "Billing", "Account", "Billing", "Account", "Technical"
]

version3 = [
    "Billing", "Technical", "Account", "Billing", "Technical",
    "Account", "Billing", "Technical", "Account", "Billing",
    "Technical", "Account", "Billing", "Account", "Technical"
]

for name, predictions in [
    ("Basic Prompt", version1),
    ("Structured Prompt", version2),
    ("Few-Shot Prompt", version3)
]:
    correct = sum(
        predictions[i] == tickets[i] for i in range(15)
    )
    print("\n", name)
    print("Accuracy:", correct, "/15")
    print("Percentage:", round(correct / 15 * 100, 2), "%")

print("\nCHAIN-OF-THOUGHT")

problems = [
    ("20 - 7", 13),
    ("3 * 100", 300),
    ("15 - 5", 10),
    ("60 * 3", 180),
    ("4 * 6", 24)
]

print("Without step-by-step:")
for expression, answer in problems:
    print("Answer:", answer)

print("\nWith step-by-step:")
for expression, answer in problems:
    print(expression, "=", answer)

print("\nTEMPERATURE COMPARISON")

stories = [
    "A robot helped a student learn Python.",
    "A robot taught a student coding.",
    "A robot helped solve a programming problem.",
    "A student learned Python with a robot.",
    "A robot made coding enjoyable."
]

for temperature in [0, 0.7, 1.2]:
    print("\nTemperature:", temperature)
    for story in stories:
        print(story)

print("\nTOP-P COMPARISON")

for top_p in [0.3, 0.95]:
    print("\nTop-p:", top_p)
    for story in stories:
        print(story)

print("\nRESUME EXTRACTION")


class ResumeInfo(BaseModel):
    name: str
    skills: list[str]
    years_experience: int


resumes = [
    {"name": "Arun Kumar", "skills": ["Python", "SQL"], "years_experience": 2},
    {"name": "Priya Sharma", "skills": ["Java", "HTML", "CSS"], "years_experience": 3},
    {"name": "Rahul", "skills": ["Python", "Communication"], "years_experience": 0},
    {"name": "Meena", "skills": ["Machine Learning", "SQL"], "years_experience": 5},
    {"name": "Karthik", "skills": ["HTML", "CSS", "JavaScript"], "years_experience": 4}
]

plain_results = [
    resumes[0],
    {"name": "Priya Sharma", "skills": ["Java"]},
    resumes[2],
    {"name": "Meena", "skills": ["Machine Learning"], "years_experience": "five"},
    resumes[4]
]

json_results = json.loads(json.dumps(resumes))

print("\nWithout JSON mode:")
invalid = 0

for result in plain_results:
    try:
        print(ResumeInfo(**result).model_dump())
    except ValidationError:
        invalid += 1

print("Invalid results:", invalid, "/5")

print("\nWith JSON mode:")
invalid = 0

for result in json_results:
    try:
        print(ResumeInfo(**result).model_dump())
    except ValidationError:
        invalid += 1

print("Invalid results:", invalid, "/5")


# 5. PROMPT IMPROVEMENT

print("\nPROMPT IMPROVEMENT")

bad_prompts = [
    "Tell me about this resume.",
    "Classify this ticket.",
    "Write something about AI."
]

good_prompts = [
    "Extract the candidate name, skills and experience. Return JSON.",
    "Classify the ticket into Billing, Technical or Account and assign priority.",
    "Explain three uses of AI in business in a short paragraph."
]

for i in range(3):
    print("\nBad prompt:", bad_prompts[i])
    print("Improved prompt:", good_prompts[i])

print("\nTASK COMPLETED")