import pandas as pd
import joblib

df = pd.read_csv("dataset/IMDB_Dataset.csv")

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("Dataset Loaded Successfully!")
print("Model Loaded Successfully!")
print("Vectorizer Loaded Successfully!")

print(df.head())
print(df.shape)
X = df["review"]
y_actual = df["sentiment"]

X_vectorized = vectorizer.transform(X)

y_predicted = model.predict(X_vectorized)

df["predicted_sentiment"] = y_predicted

print("\nPredictions Generated Successfully!")

print(df[["review", "sentiment", "predicted_sentiment"]].head(10))

false_positives = df[
    (df["sentiment"] == "negative") &
    (df["predicted_sentiment"] == "positive")
]

print("\nFalse Positives Identified!")
print("Total False Positives:", len(false_positives))

print("\nFalse Positive Examples:")
print(
    false_positives[
        ["review", "sentiment", "predicted_sentiment"]
    ].head(10)
)

sarcasm_patterns = [
    "yeah right",
    "sure",
    "great job",
    "well done",
    "what a surprise",
    "just perfect",
    "how wonderful",
    "brilliant",
    "fantastic",
    "amazing",
    "love it",
    "thanks a lot"
]

pattern = "|".join(sarcasm_patterns)

sarcasm_cases = false_positives[
    false_positives["review"].str.contains(
        pattern,
        case=False,
        na=False
    )
]

print("\nPotential Sarcasm Cases Identified!")
print("Total Potential Sarcasm Cases:", len(sarcasm_cases))

print("\nSarcasm Examples:")
print(
    sarcasm_cases[
        ["review", "sentiment", "predicted_sentiment"]
    ].head(10)
)
positive_words = [
    "good", "great", "excellent", "amazing",
    "wonderful", "fantastic", "love", "best"
]

negative_words = [
    "bad", "boring", "terrible", "awful",
    "worst", "hate", "poor", "disappointing"
]

positive_pattern = "|".join(positive_words)
negative_pattern = "|".join(negative_words)

ambiguous_cases = df[
    df["review"].str.contains(positive_pattern, case=False, na=False) &
    df["review"].str.contains(negative_pattern, case=False, na=False)
]

print("\nAmbiguous Sentiment Cases Identified!")
print("Total Ambiguous Cases:", len(ambiguous_cases))

print("\nAmbiguous Sentiment Examples:")
print(
    ambiguous_cases[
        ["review", "sentiment", "predicted_sentiment"]
    ].head(10)
)

probabilities = model.predict_proba(X_vectorized)

confidence = probabilities.max(axis=1)

df["confidence"] = confidence

confidence_threshold = 0.70

df["confidence_status"] = df["confidence"].apply(
    lambda x: "Accepted" if x >= confidence_threshold else "Uncertain"
)

print("\nConfidence Filtering Applied!")
print("Confidence Threshold:", confidence_threshold)

print("\nConfidence Status:")
print(df["confidence_status"].value_counts())

print("\nLow Confidence Predictions:")
print(
    df[df["confidence"] < confidence_threshold][
        ["review", "sentiment", "predicted_sentiment", "confidence"]
    ].head(10)
)
output_columns = [
    "review",
    "sentiment",
    "predicted_sentiment",
    "confidence",
    "confidence_status"
]

df[output_columns].to_csv(
    "error_analysis_report.csv",
    index=False
)

print("\nError Analysis Report Saved Successfully!")
print("File: error_analysis_report.csv")