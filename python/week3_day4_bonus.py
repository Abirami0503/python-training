from transformers import pipeline

print("========== MULTILINGUAL MODEL ==========")

# Load multilingual sentiment model
model = pipeline(
    "text-classification",
    model="CobuildX-AI/cbx-indic-sentiment-classifier-36M"
)

# Check model information
print("\nModel Labels:", model.model.config.id2label)
print("Model Architecture:", model.model.config.architectures)

# Tamil patriotic sentence
tamil_sentence = (
    "இந்தியாவின் ஒவ்வொரு இளைஞனும் ஒரு கனவு காணட்டும்; "
    "அந்தக் கனவு நம் தேசத்தின் எதிர்காலத்தை மாற்றட்டும்!"
)

# Perform sentiment analysis
result = model(tamil_sentence)

# Display results
print("\n========== RESULT ==========")
print("Tamil Sentence:", tamil_sentence)
print("Sentiment:", result[0]["label"])
print("Score:", round(result[0]["score"], 4))