import pickle


def predict_message(message):
    # Load model and vectorizer
    with open("models/spam_classifier_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("data/processed_data.pkl", "rb") as f:
        data = pickle.load(f)

    vectorizer = data['vectorizer']

    # Transform input
    message_tfidf = vectorizer.transform([message])
    prediction = model.predict(message_tfidf)

    return "Spam" if prediction[0] == 1 else "Not Spam"


if __name__ == "__main__":
    user_input = input("Enter email/message: ")
    result = predict_message(user_input)
    print("Prediction:", result)
