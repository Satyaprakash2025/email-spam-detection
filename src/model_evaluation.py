import pickle
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_model():
    # Load data
    with open("data/processed_data.pkl", "rb") as f:
        data = pickle.load(f)

    with open("models/spam_classifier_model.pkl", "rb") as f:
        model = pickle.load(f)

    X_test = data['X_test']
    y_test = data['y_test']

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))


if __name__ == "__main__":
    evaluate_model()
