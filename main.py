import pandas as pd

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

categories = ['sci.space', 'rec.sport.baseball', 'comp.graphics', 'talk.politics.misc']
newsgroups = fetch_20newsgroups(subset='all', categories=categories, remove=('headers','footers','quotes'))

df = pd.DataFrame({
    "text": newsgroups.data,
    "category": [newsgroups.target_names[t] for t in newsgroups.target]
})

print("number of documents:", len(df))

print("categories:", df['category'].unique())
print("\ncategory counts:")
print(df['category'].value_counts())

print("\nsome sample texts:")
for i in range(2):
    print("-", df['text'][i][:100].replace('\n',' '), "...") 
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['category'], test_size=0.2, random_state=42, stratify=df['category']
)
cv = CountVectorizer(stop_words='english', max_features=5000)
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)

X_train_cv = cv.fit_transform(X_train)
X_test_cv = cv.transform(X_test)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nstarting Naive Bayes (NB) training:")
nb = MultinomialNB()
nb.fit(X_train_cv, y_train)
y_pred_nb = nb.predict(X_test_cv)
print("Naive Bayes is now done, got the accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb, zero_division=0))

print("\nNB sample predictions:")
for i in range(3):
    print("text:", X_test.iloc[i][:80].replace('\n',' '), "...")
    print("Actual:", y_test.iloc[i], "| Predicted:", y_pred_nb[i])

print("\ntrying the Logistic Regression (LR):")
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
y_pred_lr = lr.predict(X_test_tfidf)
print("Logistic Regression is now done, got the accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr, zero_division=0))

cm = confusion_matrix(y_test, y_pred_lr, labels=lr.classes_)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=lr.classes_, yticklabels=lr.classes_)
plt.title("Confusion Matrix (LR)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
#plt.show()

def predict_text(text):
    vec = tfidf.transform([text])
    return lr.predict(vec)[0]



example1 = "Elections are starting soon"
example2 = "I would like to start working on real world projects"
example3 = "Kosovo won a small football tournament last weekend"

print("\nexample predictions:")
for ex in [example1, example2, example3]:
    print(ex, "=>", predict_text(ex))
