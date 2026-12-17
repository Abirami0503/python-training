import tiktoken
import re

models = [
    ["GPT-6 Luna", "OpenAI", "Closed", "1.05M", "Reasoning and coding"],
    ["Claude Sonnet 5.5", "Anthropic", "Closed", "1M", "Writing and analysis"],
    ["Llama 3.1", "Meta", "Open weights", "128K", "Local deployment"],
    ["Gemini 2.5 Pro", "Google", "Closed", "1M", "Multimodal tasks"]
]

print("1. MODEL COMPARISON")
print("Family | Owner | Weights | Context Window | Strengths")

for model in models:
    print(" | ".join(model))

print("\nOfficial Sources:")
print("GPT: https://developers.openai.com/api/docs/models")
print("Claude: https://platform.claude.com/docs/en/models/overview")
print("Llama: https://ai.meta.com/blog/meta-llama-3-1/")
print("Gemini: https://ai.google.dev/gemini-api/docs/models/gemini-2.5-pro")

encoding = tiktoken.get_encoding("cl100k_base")

texts = {
    "Sentence": "Artificial intelligence helps people solve problems.",

    "Paragraph": "Large language models are used in many applications. They can answer questions, summarize documents, translate languages and generate computer code.",

    "Page": """Artificial intelligence is changing the way businesses work.
Large language models understand and generate human language.
They are used in customer support and document analysis.
Tokenization is an important part of language processing.
A token can be a word, part of a word or punctuation.
Every language model has a context window.
It limits how much information the model can process.
Token usage also affects the cost of using an API.
Businesses should measure token usage before selecting a model.
They should also test the accuracy of model responses.
Proper prompts can improve the quality of answers.
Models can perform summarization and classification.
They can also extract information from documents.
Some models can generate computer programs.
However, language models can sometimes produce incorrect answers.
Their responses should be checked before business use.
Token counting helps estimate the required API budget.
Context windows help determine how much text can be processed.
These measurements are useful when building AI applications.
Responsible testing improves the reliability of AI systems.""",

    "JSON": '{"name":"Arun","skills":["Python","SQL"],"experience":2}',

    "Tamil Sentence": "வணக்கம்! செயற்கை நுண்ணறிவு மிகவும் பயனுள்ளதாக உள்ளது."
}

print("\n2. TOKEN COUNTING")
print("Text | Words | Tokens | Words per Token")

token_counts = {}

for name, text in texts.items():

    tokens = len(encoding.encode(text))

    if name == "Tamil Sentence":
        words = len(text.split())
    else:
        words = len(re.findall(r"\b[\w]+\b", text))

    words_per_token = words / tokens

    token_counts[name] = tokens

    print(name, "|", words, "|", tokens, "|",
          round(words_per_token, 2))


def estimate_cost(input_tokens, output_tokens, price_in, price_out):

    input_cost = (input_tokens / 1000000) * price_in
    output_cost = (output_tokens / 1000000) * price_out

    return input_cost + output_cost

print("\n3. MONTHLY COST CALCULATION")

chats_per_day = 1000
input_per_chat = 1500
output_per_chat = 400
days_per_month = 30

monthly_input = chats_per_day * input_per_chat * days_per_month
monthly_output = chats_per_day * output_per_chat * days_per_month

price_in = 0.10
price_out = 0.50

monthly_cost = estimate_cost(
    monthly_input,
    monthly_output,
    price_in,
    price_out
)

print("Chats per day:", chats_per_day)
print("Monthly input tokens:", monthly_input)
print("Monthly output tokens:", monthly_output)
print("Input price per million tokens: $", price_in)
print("Output price per million tokens: $", price_out)
print("Estimated monthly cost: $", round(monthly_cost, 2))


print("\n4. CONTEXT WINDOW COMPARISON")

for name, tokens in token_counts.items():

    print("\nText:", name)
    print("Token count:", tokens)
    print("Fits in 8K context:", "Yes" if tokens <= 8000 else "No")
    print("Fits in 128K context:", "Yes" if tokens <= 128000 else "No")


print("\n5. MODEL RECOMMENDATIONS")

print("\nPublic Customer Support Bot: GPT-6 Luna")
print("1. Provides good language understanding.")
print("2. Can answer customer questions.")
print("3. Supports text classification.")
print("4. Supports API integration.")
print("5. Suitable for customer support.")

print("\nPrivate On-Premise Tool: Llama 3.1")
print("1. Provides open model weights.")
print("2. Can run on private servers.")
print("3. Supports customization.")
print("4. Gives control over deployment.")
print("5. Suitable for private applications.")