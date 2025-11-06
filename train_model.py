import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib

# Sample training data (more rows can be added for better accuracy)
data = {
    'Maths':    [80, 60, 70, 50, 90, 30, 45],
    'Telugu':   [85, 65, 75, 55, 95, 35, 50],
    'Hindi':    [78, 62, 72, 52, 88, 32, 48],
    'English':  [81, 64, 73, 51, 92, 30, 49],
    'Science':  [79, 66, 74, 54, 89, 34, 47],
    'Social':   [77, 61, 71, 53, 90, 31, 46],
    'Attendance': [90, 75, 80, 60, 95, 40, 50],
    'Performance': [1, 1, 1, 0, 1, 0, 0]  # 1 = Good, 0 = Weak
}

df = pd.DataFrame(data)

X = df[['Maths', 'Telugu', 'Hindi', 'English', 'Science', 'Social', 'Attendance']]
y = df['Performance']

model = LogisticRegression()
model.fit(X, y)

joblib.dump(model, 'model.pkl')
print("✅ Model saved as model.pkl")

