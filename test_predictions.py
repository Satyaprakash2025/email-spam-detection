import pickle
import sys
sys.path.append('src')

def predict_message(message):
    # Load model and vectorizer
    try:
        with open("models/spam_classifier_model.pkl", "rb") as f:
            model = pickle.load(f)

        with open("data/processed_data.pkl", "rb") as f:
            data = pickle.load(f)

        vectorizer = data['vectorizer']

        # Transform input
        message_tfidf = vectorizer.transform([message])
        prediction = model.predict(message_tfidf)

        return "Spam" if prediction[0] == 1 else "Not Spam"
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure to run the full pipeline first.")
        return None

# Test messages
test_messages = [
    "hii",
    "sir",
    "Congratulations! You've won $1000! Click here now!",
    "FREE MONEY! No strings attached! Act now!",
    "Hi, can we schedule a meeting for tomorrow?",
    "URGENT: Your account will be closed! Call now!",
    "Thanks for your help with the project yesterday.",
    "Limited time offer! Buy now and save 90%!"
]

print("Spam Detection Results:")
print("=" * 50)

for msg in test_messages:
    result = predict_message(msg)
    if result:
        print(f"Message: '{msg}'")
        print(f"Prediction: {result}")
        print("-" * 30)