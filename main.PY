import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load the data as a pandas table
df = load_iris(as_frame=True).frame
print(df.head())
print(df.shape)

# 2. Split into inputs (X) and the answer (y)
X = df.drop(columns="target")   # the measurements
y = df["target"]                # the species (0, 1 or 2)

# 3. Hold back some data the model never sees while learning
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(X_train.shape, X_test.shape)

# 4. Create the model and let it learn
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# 5. Test it on the data it hasn't seen
print("Accuracy:", model.score(X_test, y_test))
print("Predictions:", model.predict(X_test[:5]))
print("Actual:     ", y_test[:5].values)
