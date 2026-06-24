#library

import os
import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# creating folder

os.makedirs("models", exist_ok=True)
os.makedirs("outputs",exist_ok=True)

# data 

data = {
    "text" : [
        #positive
        "I love this app",
        "This product is amazing",
        "The service was excellent",
        "I am very happy with the experience",
        "The quality is great",
        "I really enjoyed using this service",
        "The delivery was fast and smooth",
        "Customer support was very helpful",
        "This is the best product I have used",
        "The app works perfectly",
        "I am satisfied with this purchase",
        "The experience was wonderful",
        "Everything was easy and simple",
        "The product exceeded my expectations",
        "I would recommend this to everyone",
        "The team did a fantastic job",
        "This service is reliable and useful",
        "I had a positive experience",
        "The design is clean and beautiful",
        "The performance is impressive",
        "I like how simple this app is",
        "This product makes my life easier",
        "The support team solved my problem quickly",
        "The price is fair for the quality",
        "I will definitely use this again",
        #negative
        "I hate this app",
        "This product is terrible",
        "The service was awful",
        "I am very disappointed",
        "The quality is bad",
        "I really regret using this service",
        "The delivery was slow and frustrating",
        "Customer support was not helpful",
        "This is the worst product I have used",
        "The app does not work properly",
        "I am not satisfied with this purchase",
        "The experience was horrible",
        "Everything was difficult and confusing",
        "The product did not meet my expectations",
        "I would not recommend this to anyone",
        "The team did a poor job",
        "This service is unreliable and useless",
        "I had a negative experience",
        "The design is messy and ugly",
        "The performance is disappointing",
        "I dislike how slow this app is",
        "This product makes things harder",
        "The support team ignored my problem",
        "The price is too high for the quality",
        "I will never use this again"
    ],
    "sentiment" : [
        #positive = 1
        1,1,1,1,1,
        1,1,1,1,1,
        1,1,1,1,1,
        1,1,1,1,1,
        1,1,1,1,1,

        #negative = 0 
        0,0,0,0,0,
        0,0,0,0,0,
        0,0,0,0,0,
        0,0,0,0,0,
        0,0,0,0,0
    ]
}

#convert to pandas 

df = pd.DataFrame(data)

x = df["text"]
y = df["sentiment"]

# train test 

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    random_state=42,
    test_size=0.3,
    stratify=y
)

#define models

models = {
    "Logistic count" : Pipeline([
        ("vectorizer",CountVectorizer()),
        ("model",LogisticRegression())
    ]),
    
    "Logistic TFIDF" : Pipeline([
        ("vectorizer",TfidfVectorizer()),
        ("model",LogisticRegression())
    ]),

    "Naive bayes Count" : Pipeline([
        ("vectorizer",CountVectorizer()),
        ("model",LogisticRegression())
    ]),

    "Naive bayes TFIDF" : Pipeline([
        ("vectorizer",TfidfVectorizer()),
        ("model",LogisticRegression())
    ]),
}

# train and evaluate 

results = []

for model_name , model in models.items():
    print("="*50)
    print(model_name)
    print("="*50)

    model.fit(x_train,y_train)

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)
    print(f"Original numbers: {y_test}")
    print(f"Predict numbers: {y_pred}")
    print(f"Probability numbers: {y_proba}")

    accuracy = accuracy_score(y_test,y_pred)
    print(accuracy)
    print(f"Confusion matrix: {confusion_matrix(y_test,y_pred)}")
    print(f"Classification report: {classification_report(y_test,y_pred)}")

    results.append({
        "model":model_name,
        "accuracy":accuracy
    })
    print()


# gridsearch cv

pipeline = Pipeline([
    ("vectorizer",TfidfVectorizer()),
    ("model",LogisticRegression()),
    ])

param_grid = {
    "vectorizer__ngram_range" : [(1,1),(1,2)],
    "vectorizer__max_features" : [None,100,500],
    "model__C" : [0.1,1,10],
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

grid.fit(x,y)

print("="*50)
print("best model from GridSearchCV")
print("="*50)

print(f"best cross validation : {grid.best_score_}")
print(f"best parameters:{grid.best_params_}")

#save best model 

best_model = grid.best_estimator_

model_path = os.path.join("models","sentiment_model.pkl")

joblib.dump(best_model,model_path)

print(f"best model savet to {model_path}")

# test new data

sample_text = ["This app is amazing and very useful"]

prediction = best_model.predict(sample_text)
Probability = best_model.predict_proba(sample_text)

print("="*50)
print("Sample test prediction")
print("="*50)

print("="*50)
print("Sample test probability")
print("="*50)

if prediction[0] == 1:
    print("\nResult: Positive sentiment")
else:
    print("\nResult: Negative sentiment")


# save model comparison 

results_df = pd.DataFrame(results)

results_path = os.path.join("outputs","model_results_pkl")

results_df.to_csv(results_path,index=False)

print(f"\nModel results saved to: {results_path}")