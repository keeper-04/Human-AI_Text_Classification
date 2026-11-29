import pandas as pd
import nltk

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

from word2vec_model import Word2VecLR

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

best_configurations = {
    "A": {
        "vector_size": 300,
        "window": 3,
        "min_count": 5,
        "sg": 0,
        "epochs": 20,
        "remove_stopwords": False,
        "expand_contractions": False
    },

    "B": {
        "vector_size": 300,
        "window": 10,
        "min_count": 5,
        "sg": 0,
        "epochs": 20,
        "remove_stopwords": False,
        "expand_contractions": False
    },

    "C": {
        "vector_size": 200,
        "window": 10,
        "min_count": 5,
        "sg": 0,
        "epochs": 30,
        "remove_stopwords": False,
        "expand_contractions": False
    }
}

results = []
misclassified_examples = []

for challenge, parameters in best_configurations.items():

    if parameters is None:
        continue

    print(f"\nChallenge {challenge}")

    train = pd.read_csv(f"datasets/data/{challenge}/train.csv")
    test = pd.read_csv(f"datasets/data/{challenge}/test.csv")

    X_train = train["text"]
    y_train = train["label"]

    X_test = test["text"]

    # Initialize final model
    model = Word2VecLR(**parameters)

    # Train using the entire training dataset
    model.fit(X_train, y_train)

    # Predict test labels
    y_pred = model.predict(X_test)

    predictions = pd.DataFrame({"id": test["id"],"label": y_pred.astype(int)})

    predictions.to_csv(f"predictions_{challenge}.csv",index=False)

    if "label" in test.columns:

        y_test = test["label"]

        results.append({
            "challenge": challenge,
            "model": "Word2Vec + LR",

            "accuracy": accuracy_score(y_test, y_pred),

            "precision_macro": precision_score(
                y_test, y_pred, average="macro",
                zero_division=0
            ),

            "recall_macro": recall_score(
                y_test, y_pred, average="macro",
                zero_division=0
            ),

            "f1_macro": f1_score(
                y_test, y_pred, average="macro",
                zero_division=0
            ),

            "precision_weighted": precision_score(
                y_test, y_pred, average="weighted",
                zero_division=0
            ),

            "recall_weighted": recall_score(
                y_test, y_pred, average="weighted",
                zero_division=0
            ),

            "f1_weighted": f1_score(
                y_test, y_pred, average="weighted",
                zero_division=0
            )
        })

        print(classification_report(
            y_test, y_pred, zero_division=0
        ))

        # Store incorrect predictions
        errors = pd.DataFrame({
            "challenge": challenge,
            "id": test["id"],
            "text": X_test,
            "actual_label": y_test,
            "predicted_label": y_pred
        })

        errors = errors[
            errors["actual_label"] != errors["predicted_label"]
        ]

        misclassified_examples.append(errors)

if results:

    results_df = pd.DataFrame(results)

    results_df.to_csv("word2vec_test_results.csv",index=False)

    print("\nFinal test results:")
    print(results_df)

if misclassified_examples:

    errors_df = pd.concat(
        misclassified_examples,
        ignore_index=True
    )

    errors_df.to_csv(
        "word2vec_misclassified_examples.csv",
        index=False
    )