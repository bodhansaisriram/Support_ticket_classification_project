# Smart Support Ticket Classification & Priority Prediction System

## Overview

This project automatically classifies IT support tickets and assigns priority levels using Natural Language Processing (NLP) and Machine Learning.

The system helps support teams:

- Categorize tickets automatically
- Identify urgent issues faster
- Reduce manual triaging effort
- Improve response times

---

## Features

### Ticket Classification

Automatically predicts categories such as:

- Hardware
- Access
- Storage
- Purchase
- HR Support
- Administrative Rights
- Internal Project
- Miscellaneous

### Priority Prediction

Assigns:

- High
- Medium
- Low

priority levels based on ticket content.

### NLP Pipeline

- Text Cleaning
- Stopword Removal
- Lemmatization
- TF-IDF Vectorization

### Machine Learning

Models evaluated:

- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM

### Analytics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Streamlit Dashboard

Interactive ticket prediction interface.

---

## Dataset

IT Service Ticket Classification Dataset

Columns:

- Document
- Topic_group

---

## Project Structure

Support-Ticket-Classification-System/

├── app.py

├── train.py

├── predict.py

├── requirements.txt

├── README.md

├── data/

│ └── tickets.csv

├── models/

│ ├── category_model.pkl

│ └── tfidf_vectorizer.pkl

├── src/

│ ├── preprocess.py

│ ├── classifier.py

│ ├── priority.py

│ ├── evaluate.py

│ └── utils.py

├── notebooks/

│ └── Ticket_Classification.ipynb

└── outputs/

├── confusion_matrix.png

└── classification_report.txt

---

## Workflow

Ticket Text

↓

Preprocessing

↓

TF-IDF Vectorization

↓

Classification Model

↓

Category Prediction

↓

Priority Engine

↓

Support Dashboard

---

## Example

Input:

Unable to access VPN after password reset.

Output:

Category: Access

Priority: High

Route To: Access Management Team

Confidence: 92%

---

## Future Improvements

- Deep Learning Models
- BERT Classification
- Auto Ticket Routing
- Multi-language Support
- Real-time Monitoring Dashboard

---

## Author
