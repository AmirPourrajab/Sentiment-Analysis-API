this project is about the texts that customer write for ous. we have to understand the sentences is POSITIVE or NEGATIVE
ML is just works with numbers. in this question whichh i said is about sentances SO we have to convert the WORDS to NUMBERS by
using two items : 1. CountVectorizer 2. TF-IDF vectorizer

1. We have to write the modules we use in Requirements.txt
2. by using CMD we have to go to the folder of project and write : C:/Python314/python.exe -m pip install -r requirements.txt
3. write the Train file. Countvectorizer is for counting the words we have. Tfidvector: is counting the quanlity of words nit the numbers of we have
naive bayes MultinomialNB is a simple and good model for TEXT CLASSIFICATION. 



# Sentiment Analysis API

This project is a machine learning API that predicts whether a text has positive or negative sentiment.

The model receives a text input and returns the sentiment prediction as JSON.

---

## Project Goal

The goal of this project is to build an end-to-end NLP machine learning workflow:

1. Create a sentiment dataset
2. Convert text into numerical features
3. Train multiple text classification models
4. Evaluate model performance
5. Save the best model
6. Load the saved model in a Flask API
7. Send text data to the API
8. Return sentiment prediction as JSON

The target variable is:

- `0` = Negative sentiment
- `1` = Positive sentiment

---

## Dataset

The dataset contains two columns:

| Column | Description |
|---|---|
| `text` | Input sentence or review |
| `sentiment` | Target label, where `0` means negative and `1` means positive |

---

## Models Used

The project compares four text classification pipelines:

- CountVectorizer + Logistic Regression
- TfidfVectorizer + Logistic Regression
- CountVectorizer + Multinomial Naive Bayes
- TfidfVectorizer + Multinomial Naive Bayes

The final model is selected using GridSearchCV and saved with Joblib.

---

## Techniques Used

- Pandas DataFrame
- Train/Test Split
- Stratified splitting
- CountVectorizer
- TfidfVectorizer
- Logistic Regression
- Multinomial Naive Bayes
- Pipeline
- GridSearchCV
- Accuracy Score
- Confusion Matrix
- Classification Report
- Model saving with Joblib
- Flask API
- JSON request and response
- API testing with Requests

---

## Project Structure

```text
sentiment-analysis-api/
│
├── train_model.py
├── app.py
├── test_request.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── sentiment_model.pkl
│
└── outputs/
    └── model_results.csv