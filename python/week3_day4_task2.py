from transformers import pipeline

print("========== BERT FILL-MASK ==========")

bert = pipeline("fill-mask", model="bert-base-uncased")

sentences = [
    "I love to learn [MASK].",
    "The capital of France is [MASK].",
    "Python is a popular [MASK] language."
]

for sentence in sentences:
    result = bert(sentence)
    print("\nSentence:", sentence)
    print("Predicted Word:", result[0]["token_str"])
    print("Score:", result[0]["score"])

print("\n========== GPT-2 TEXT GENERATION ==========")

gpt = pipeline("text-generation", model="gpt2")

prompts = [
    "Artificial intelligence is",
    "Deep learning helps computers",
    "Python programming is useful because"
]

for prompt in prompts:
    result = gpt(
        prompt,
        max_new_tokens=30,
        temperature=0.7,
        do_sample=True
    )

    print("\nPrompt:", prompt)
    print("Generated Text:", result[0]["generated_text"])

print("\n========== BERT VS GPT COMPARISON ==========")

print("""
Feature          BERT                    GPT
Architecture     Encoder-only            Decoder-only
Reads/Writes     Reads both directions   Reads left to right
Best For         Understanding text      Generating text
Example Tasks    Classification, NER     Text generation, drafting
""")

print("========== MODEL PARAMETERS ==========")

bert_parameters = sum(
    parameter.numel() for parameter in bert.model.parameters()
)

gpt_parameters = sum(
    parameter.numel() for parameter in gpt.model.parameters()
)

print("BERT Parameters:", bert_parameters)
print("GPT Parameters:", gpt_parameters)

print("\n========== MODEL SELECTION ==========")

print("""
1. BERT understands context from both directions.
2. BERT is suitable for ticket classification.
3. GPT generates human-like text using previous context.
4. GPT is suitable for drafting customer support replies.
""")