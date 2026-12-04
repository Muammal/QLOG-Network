"""Machine learning part: classify packets as normal, dos, port_scan or brute_force.

Author: Mustafa L. Saiwan
"""
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from make_dataset import make_dataset

FEATURES = ["packet_size", "protocol", "src_port", "dst_port",
            "packets_per_sec", "duration_ms", "syn_flag"]
PROTOCOLS = {"TCP": 0, "UDP": 1, "ICMP": 2}  # the model only understands numbers
MODEL_FILE = "model.pkl"


def prepare(df):
    """Pick the input columns and turn protocol names into numbers."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = df[FEATURES].copy()
    X["protocol"] = X["protocol"].str.upper().map(PROTOCOLS)
    if X.isnull().any().any():
        raise ValueError("Empty value or unknown protocol (use TCP, UDP or ICMP)")
    return X


def train(csv_file="packets.csv"):
    if not os.path.exists(csv_file):
        make_dataset(csv_file)
    df = pd.read_csv(csv_file)                       # 1. load the data
    X, y = prepare(df), df["label"]                  # 2. questions and answers
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)  # 3. hide 20% for the exam

    models = {                                       # 4. compare two models
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    print("Model            Cross-validation   Test accuracy")
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=5).mean()
        model.fit(X_train, y_train)                  # learn
        test = accuracy_score(y_test, model.predict(X_test))  # take the exam
        print(f"{name:<17}{cv:>16.1%}{test:>16.1%}")

    best = models["Random Forest"]                   # 5. details of the final model
    predictions = best.predict(X_test)
    print("\nRandom Forest report")
    print(classification_report(y_test, predictions, digits=3))
    print("Confusion matrix (rows = truth, columns = prediction)")
    print(pd.DataFrame(confusion_matrix(y_test, predictions, labels=best.classes_),
                       index=best.classes_, columns=best.classes_))
    print("\nWhich clues matter most:")
    print(pd.Series(best.feature_importances_, index=FEATURES)
          .sort_values(ascending=False).round(3).to_string())
    print("\nRules of the single Decision Tree (easy to show in the presentation):")
    print(export_text(models["Decision Tree"], feature_names=FEATURES))

    joblib.dump(best, MODEL_FILE)                    # 6. save the trained model
    print(f"Model saved to {MODEL_FILE}")
    return best


def analyze_log(df):
    """For the CSV upload tab: returns the table with a 'prediction' column."""
    model = joblib.load(MODEL_FILE)
    result = df.copy()
    result["prediction"] = model.predict(prepare(df))
    return result


def predict_packet(packet_size, protocol, src_port, dst_port,
                   packets_per_sec, duration_ms, syn_flag):
    """For the single packet tab: returns one label as text."""
    values = [packet_size, protocol, src_port, dst_port,
              packets_per_sec, duration_ms, syn_flag]
    return analyze_log(pd.DataFrame([values], columns=FEATURES))["prediction"].iloc[0]


if __name__ == "__main__":  # runs only with: python packet_ml.py
    train()
    print("\nTest packet (flood):", predict_packet(60, "TCP", 50000, 80, 4000, 100, 1))
    print("Test packet (web):  ", predict_packet(900, "TCP", 50000, 443, 30, 1200, 0))
