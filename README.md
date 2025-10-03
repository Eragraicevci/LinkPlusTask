Here is my solution for the task we were given (LinkPlus AI)

This is a Python project that tries to figure out what category a text belongs to (wither space, sports, or politics.)

## Dataset

As for the dataset part, I used a small part of the 20 Newsgroups dataset (directly from scikit-learn).
from it, I picked these categories,
sci.space, rec.sport.baseball, comp.graphics, talk.politics.misc

here is the link to the dataset source: [20 Newsgroups Dataset](https://scikit-learn.org/0.24/datasets/real_world.html#newsgroups-dataset)

## more details about what I did

- Loaded the dataset in Python
- Split it into training and test sets
- Turned the text into numbers using TF-IDF and CountVectorizer
- Trained two simple models: Naive Bayes and Logistic Regression
- Checked how they did (accuracy, precision, recall, F1)
- Made a function where you can type a new sentence and see what category it predicts
- Compared the two models and also plotted a confusion matrix for Logistic Regression

## Example

based on the example sentence u use, u will get the result accordingly
Keep in mind: some example sentences in main.py, might not map perfectly to the trained categories

## How to Run

- install required libraries: pip install pandas scikit-learn matplotlib seaborn
- run the script: python main.py
