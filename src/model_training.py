import pickle
from sklearn.naive_bayes import MultinomialNB


def train_model():
    # Load processed data
    with open("data/processed_data.pkl", "rb") as f:
        data = pickle.load(f)

    X_train = data['X_train']
    y_train = data['y_train']

    # Train model
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Save model
    with open("models/spam_classifier_model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("✅ Model trained and saved successfully.")


if __name__ == "__main__":
    train_model()
