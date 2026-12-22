# Handwritten-Digit-Recognition-using-Machine-Learning
A Machine Learning classification project that recognizes handwritten digits (0–9) using the Scikit-learn Digits Dataset. The project applies two classification algorithms, Gaussian Naive Bayes and Logistic Regression, to train models, predict handwritten digits, and compare their performance using accuracy scores. 

```python

import pandas as pd

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score


digits = load_digits()


df = pd.DataFrame(digits.data)
df['digit'] = digits.target


print("First 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nNumber of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nFeature names:")
print(digits.feature_names)

print("\nTarget names:")
print(digits.target_names)

print("\nDataset information:")
print(df.info())

print("\nDataset description:")
print(df.describe())

print("\nDigit distribution:")
print(df['digit'].value_counts().sort_index())


X = digits.data
y = digits.target


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nX_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


model_NB = GaussianNB()
model_NB.fit(X_train, y_train)


y_pred_NB = model_NB.predict(X_test)


accuracy_NB = accuracy_score(y_test, y_pred_NB)

print("\nNaive Bayes Accuracy:", accuracy_NB)


model_LR = LogisticRegression(max_iter=1000)
model_LR.fit(X_train, y_train)


y_pred_LR = model_LR.predict(X_test)


accuracy_LR = accuracy_score(y_test, y_pred_LR)

print("\nLogistic Regression Accuracy:", accuracy_LR)


if accuracy_NB > accuracy_LR:
    print("\nNaive Bayes is better")

elif accuracy_LR > accuracy_NB:
    print("\nLogistic Regression is better")

else:
    print("\nBoth models have the same accuracy")


results = pd.DataFrame({
    'Model': ['Naive Bayes', 'Logistic Regression'],
    'Accuracy': [accuracy_NB, accuracy_LR]
})

print("\nFinal Results:")
print(results)
```
