import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load data
data = pd.read_csv("movies.csv")

# Encode Genre
le = LabelEncoder()
data["Genre"] = le.fit_transform(data["Genre"])

# Target column
data["Success"] = data["Revenue"].apply(lambda x: 1 if x >= 100000000 else 0)

# Features
X = data[["Budget", "Genre", "Runtime", "Rating"]]
y = data["Success"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
print("Model Accuracy:", model.score(X_test, y_test))

# Graph
plt.bar(X.columns, model.feature_importances_)
plt.title("Feature Importance")
plt.show()

# Prediction
print("\n--- Movie Prediction ---")
budget = float(input("Budget: "))
genre = le.transform([input("Genre: ")])[0]
runtime = int(input("Runtime: "))
rating = float(input("Rating: "))

result = model.predict([[budget, genre, runtime, rating]])

if result[0] == 1:
    print("Movie Predicted: HIT")
else:
    print("Movie Predicted: FLOP")