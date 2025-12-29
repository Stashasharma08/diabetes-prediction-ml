# Diabetes Risk Prediction System
# Beginner Friendly Machine Learning Project

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Load the dataset
data = pd.read_csv("diabetes.csv")

# 3. Display first 5 rows
print(data.head())

# 4. Check dataset information
print(data.info())

# 5. Check for missing values
print(data.isnull().sum())

# 6. Split features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# 7. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 9. Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# 10. Make predictions
y_pred = model.predict(X_test)

# 11. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Classification Report
print("Classification Report:\n", classification_report(y_test, y_pred))

# 12. Visualize Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# 13. Final Prediction Example
sample_data = np.array([[2, 120, 70, 20, 79, 25.0, 0.5, 28]])
sample_data = scaler.transform(sample_data)

prediction = model.predict(sample_data)

if prediction[0] == 1:
    print("Person is at risk of Diabetes")
else:
    print("Person is NOT at risk of Diabetes")
