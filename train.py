import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

df = pd.read_csv("data/samples.csv", header=None)
X, y = df.iloc[:, 1:].values, df.iloc[:, 0].values
print(df[0].value_counts().to_string())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xtr, ytr)
print(classification_report(yte, clf.predict(Xte)))
joblib.dump(clf.fit(X, y), "model.joblib")
print("saved model.joblib")
