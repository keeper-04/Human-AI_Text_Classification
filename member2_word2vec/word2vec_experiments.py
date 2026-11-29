import pandas as pd
import nltk

from sklearn.model_selection import train_test_split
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

experiments = {
    "Baseline": {},

    "Vector size 200": {"vector_size": 200},

    "Vector size 300": {"vector_size": 300},

    "CBOW": {"sg": 0},

    "Min count 2": {"min_count": 2},

    "Min count 5": {"min_count": 5},

    "Epochs 20": {"epochs": 20},

    "Epochs 30": {"epochs": 30},

    "Window 3": {"window": 3},

    "Window 10": {"window": 10},

    "Keep stopwords": {"remove_stopwords": False},

    "No contraction expansion": {
        "expand_contractions": False
    },

    "Combined configuration A": {
        "vector_size": 300,
        "window": 3,
        "min_count": 5,
        "sg": 0,
        "epochs": 20,
        "remove_stopwords": False,
        "expand_contractions": False
    }

    
}
challenges = ["A", "B", "C"]

results = []
for challenge in challenges:

    print(f"\nChallenge {challenge}")

    train = pd.read_csv(f"datasets/data/{challenge}/train.csv")

    X_train = train["text"]
    y_train = train["label"]

    X_train_exp, X_val, y_train_exp, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=123,
        stratify=y_train
    )

    for name, parameters in experiments.items():

        print(f"\nExperiment: {name}")

        # Initialize model
        model = Word2VecLR(**parameters)

        # Train model
        model.fit(X_train_exp, y_train_exp)

        # Predict validation labels
        y_pred = model.predict(X_val)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_val, y_pred)

        precision_macro = precision_score(
            y_val, y_pred, average="macro", zero_division=0
        )

        recall_macro = recall_score(
            y_val, y_pred, average="macro", zero_division=0
        )

        f1_macro = f1_score(
            y_val, y_pred, average="macro", zero_division=0
        )

        precision_weighted = precision_score(
            y_val, y_pred, average="weighted", zero_division=0
        )

        recall_weighted = recall_score(
            y_val, y_pred, average="weighted", zero_division=0
        )

        f1_weighted = f1_score(
            y_val, y_pred, average="weighted", zero_division=0
        )

        results.append({
            "challenge": challenge,
            "model": "Word2Vec + LR",
            "experiment": name,
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "precision_weighted": precision_weighted,
            "recall_weighted": recall_weighted,
            "f1_weighted": f1_weighted
        })

        print(classification_report(
            y_val, y_pred, zero_division=0
        ))

        print("Accuracy:", accuracy)
        print("Macro F1:", f1_macro)

        # Save results after each experiment
        results_df = pd.DataFrame(results)
        results_df.to_csv(
            "word2vec_validation_results.csv",
            index=False
        )

# Select best configuration per challenge after all experiments
best_results = results_df.loc[
    results_df.groupby("challenge")["f1_macro"].idxmax()
]

print("\nBest configuration per challenge:")

print(best_results[
["challenge", "experiment", "accuracy", "f1_macro"]])

best_results.to_csv(
    "word2vec_best_configurations.csv",
    index=False
)