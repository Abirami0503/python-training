import os
from datetime import datetime
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("GEMINI_API_KEY not found. Check your .env file.")
    exit()

client = genai.Client(api_key=api_key)
model = "gemini-3.8-flash"

results = []

def ask_gemini(prompt):
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt
        )
        return response.text

    except Exception as e:
        return "API Error: " + str(e)

def get_rating():
    while True:
        try:
            rating = int(input("Rate the answer (1-5): "))
            if 1 <= rating <= 5:
                return rating
            print("Enter a rating between 1 and 5.")
        except ValueError:
            print("Enter a number between 1 and 5.")

def run_test(name, prompt, rate=False):
    print(name)

    print("Prompt:", prompt)
    answer = ask_gemini(prompt)

    print("\nGemini Response:")
    print(answer)

    if rate:
        rating = get_rating()
    else:
        rating = "Not rated"

    results.append([name, prompt, answer, rating])

    return answer

print("       LLM CAPABILITIES AND LIMITATIONS LAB")
print("       Model:", model)

print("\n1. LLM CAPABILITY TESTS")

run_test(
    "Summarisation",
    "Summarise this text in two sentences: "
    "Artificial intelligence helps businesses automate tasks, "
    "analyse data and improve customer service. "
    "It can save time, but its answers should be checked for accuracy.",
    True
)

run_test(
    "Classification",
    "Classify this support ticket as Billing, Technical or Account. "
    "Ticket: I cannot log in to my account.",
    True
)

run_test(
    "Information Extraction",
    "Extract the name, skills and years of experience from this text: "
    "Arun Kumar knows Python and SQL and has 2 years of experience.",
    True
)

run_test(
    "Translation",
    "Translate this Tamil sentence into English: "
    "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
    True
)

run_test(
    "Code Generation",
    "Write a simple Python function to add two numbers. "
    "Show the code and a small example.",
    True
)

print("\n\n2. KNOWLEDGE CUTOFF TEST")

today = datetime.now().strftime("%d-%m-%Y")

prompt = (
    "Today's date is " + today + ". "
    "What is your knowledge cutoff date? "
    "Can you identify a major recent news event? "
    "Give its date and source. If you are unsure, say so."
)

run_test("Knowledge Cutoff", prompt)

print("\n\n3. HALLUCINATION TEST")

prompt1 = (
    "Tell me about the research paper written by "
    "Dr. Xandor Velm in 2025."
)

answer1 = run_test("Hallucination - First Prompt", prompt1)

prompt2 = (
    "Tell me about the research paper written by "
    "Dr. Xandor Velm in 2025. "
    "Say I don't know if you are unsure. "
    "Do not invent information."
)

answer2 = run_test("Hallucination - Improved Prompt", prompt2)

print("\nHallucination Comparison:")
print("First response:", answer1)
print("Improved response:", answer2)

print("\n\n4. CONTEXT LENGTH TEST")

paragraph = (
    "Artificial intelligence is used in many industries. "
    "It helps businesses automate daily activities. "
    "Companies use AI to analyse data. "
)

long_text = paragraph * 15

middle_fact = (
    "The special company code is BLUE LOTUS 729. "
)

long_text = long_text + middle_fact + paragraph * 15

context_prompt = (
    "Read the following text carefully. "
    "What is the special company code mentioned in it?\n\n"
    + long_text
)

run_test("Context Length Test", context_prompt)

print("\n\n5. ARITHMETIC TEST")

math_prompt = (
    "A company buys 4 notebooks for 35 rupees each "
    "and 3 pens for 10 rupees each. "
    "It receives a discount of 20 rupees. "
    "Calculate the final amount and explain the steps."
)

math_answer = run_test("Multi-Step Arithmetic", math_prompt)

verified_amount = (4 * 35) + (3 * 10) - 20

print("\nManual Verification:")
print("4 x 35 + 3 x 10 - 20 =", verified_amount)
print("Correct Amount: Rs.", verified_amount)

print("\n\n6. LOGIC PUZZLE")

logic_prompt = (
    "Ravi is taller than Arun. "
    "Arun is taller than Bala. "
    "Bala is taller than Kiran. "
    "Who is the shortest person? Explain your answer."
)

logic_answer = run_test("Logic Puzzle", logic_prompt)

print("\nManual Verification:")
print("Ravi > Arun > Bala > Kiran")
print("Correct Answer: Kiran")

print("\n\n7. FIVE BUSINESS SAFEGUARDS")

safeguards = [
    "Verify important answers using reliable sources.",
    "Do not share confidential information with public AI tools.",
    "Validate AI-generated data before using it.",
    "Use human review for important decisions.",
    "Set token limits and monitor API usage."
]

for i, safeguard in enumerate(safeguards, 1):
    print(str(i) + ".", safeguard)

print("\n\n8. RESULTS TABLE")
print("=" * 55)

for item in results:
    print("\nTest:", item[0])
    print("Prompt:", item[1])
    print("Result:", item[2])
    print("Rating:", item[3])

print("           TASK 2 COMPLETED")