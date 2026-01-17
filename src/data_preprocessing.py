import pandas as pd
import pickle
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text


def preprocess_data():
    # Load dataset
    df = pd.read_csv("data/spam_emails.csv", encoding="latin-1")
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']

    # Encode labels
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Clean text
    df['message'] = df['message'].apply(clean_text)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label'], test_size=0.2, random_state=42
    )

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Save processed data
    processed_data = {
        "X_train": X_train_tfidf,
        "X_test": X_test_tfidf,
        "y_train": y_train,
        "y_test": y_test,
        "vectorizer": vectorizer
    }

    with open("data/processed_data.pkl", "wb") as f:
        pickle.dump(processed_data, f)

    print("✅ Data preprocessing completed and saved.")


if __name__ == "__main__":
    preprocess_data()
