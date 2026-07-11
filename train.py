# ============================================================
#            Spam SMS Detection using Machine Learning
#                  CODSOFT Internship - Task 4
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import re
import string
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import nltk
from nltk.corpus import stopwords

# ------------------------------------------------------------
# Download NLTK Stopwords
# ------------------------------------------------------------
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

# ------------------------------------------------------------
# Banner
# ------------------------------------------------------------
print("=" * 65)
print("        Spam SMS Detection using Machine Learning")
print("=" * 65)

# ------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------
print("\nLoading dataset...")

df = pd.read_csv("spam.csv", encoding="latin-1")

# Remove unwanted columns (dataset contains empty columns)
df = df.iloc[:, :2]

# Rename columns
df.columns = ["Label", "Message"]

print("Dataset Loaded Successfully!\n")

# ------------------------------------------------------------
# Dataset Overview
# ------------------------------------------------------------
print("=" * 65)
print("Dataset Information")
print("=" * 65)

print(f"Total Messages : {len(df)}")
print(f"Spam Messages  : {(df['Label']=='spam').sum()}")
print(f"Ham Messages   : {(df['Label']=='ham').sum()}")

print("\nMissing Values")
print(df.isnull().sum())

print("\nFirst 5 Records")
print(df.head())

# ------------------------------------------------------------
# Encode Labels
# ham = 0
# spam = 1
# ------------------------------------------------------------
df["Label"] = df["Label"].map({"ham": 0, "spam": 1})

# ------------------------------------------------------------
# Text Cleaning Function
# ------------------------------------------------------------
def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans("", "", string.punctuation))

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

print("\nCleaning SMS messages...")

df["Clean_Message"] = df["Message"].apply(clean_text)

print("Cleaning Completed!")

# ------------------------------------------------------------
# Message Length
# ------------------------------------------------------------
df["Length"] = df["Message"].apply(len)

print("\nAverage Message Length :", round(df["Length"].mean(), 2))

# ------------------------------------------------------------
# Train Test Split
# ------------------------------------------------------------
X = df["Clean_Message"]
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ------------------------------------------------------------
# TF-IDF Vectorization
# ------------------------------------------------------------
print("\nCreating TF-IDF Features...")

vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

print("TF-IDF Completed!")

# ------------------------------------------------------------
# Train Model
# ------------------------------------------------------------
print("\nTraining Multinomial Naive Bayes Model...")

model = MultinomialNB()

model.fit(X_train, y_train)

print("Model Training Completed!")

# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n" + "=" * 65)
print("Model Performance")
print("=" * 65)

print(f"Accuracy : {accuracy * 100:.2f}%")

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------
cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

plt.title("Spam SMS Detection - Confusion Matrix")

plt.show()

# ------------------------------------------------------------
# Save Model
# ------------------------------------------------------------
joblib.dump(model, "spam_sms_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")

# ------------------------------------------------------------
# Prediction Loop
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("SMS Prediction")
print("=" * 65)

while True:

    sms = input("\nEnter SMS (type exit to quit): ")

    if sms.lower() == "exit":
        break

    sms = clean_text(sms)

    vector = vectorizer.transform([sms])

    prediction = model.predict(vector)[0]

    if prediction == 1:
        print("Prediction : SPAM")
    else:
        print("Prediction : HAM")

print("\nThank you for using Spam SMS Detector!")