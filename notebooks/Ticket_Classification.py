import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("../data/tickets.csv")

# Preprocessing
from src.preprocess import preprocess_text
df["clean_text"] = df["Document"].apply(preprocess_text)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["clean_text"])
y = df["Topic_group"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = LinearSVC()
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
print(classification_report(y_test, preds))

# Sample Prediction
sample_ticket = "Unable to login to VPN"
sample_vector = vectorizer.transform([sample_ticket])

prediction = model.predict(sample_vector)

print("Predicted Category:", prediction[0])