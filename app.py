from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    subjects = ['Maths', 'Telugu', 'Hindi', 'English', 'Science', 'Social']
    
    # Collect marks and attendance
    inputs = [int(request.form[sub.lower()]) for sub in subjects]
    attendance = int(request.form['attendance'])

    # Prepare input for model prediction
    full_input = inputs + [attendance]
    prediction = model.predict([full_input])[0]

    # Calculate total marks and percentage
    total_marks = sum(inputs)
    percentage = round(total_marks / (len(subjects) * 100) * 100, 2)

    # Identify failed subjects (< 35)
    failed_subjects = [subject for subject, mark in zip(subjects, inputs) if mark < 35]
    status = "Fail" if failed_subjects else "Pass"

    # Learning resources (platform names only — no links)
    platform_names = {
        'Maths': 'Khan Academy',
        'Telugu': 'Typing Baba (Telugu)',
        'Hindi': 'Typing Baba (Hindi)',
        'English': 'EnglishClass101',
        'Science': 'LearnCBSE',
        'Social': 'BYJU\'S'
    }

    # Suggestions for weak/failed subjects
    suggestions = {}
    for subject, mark in zip(subjects, inputs):
        if (status == "Fail" and mark < 35) or (status == "Pass" and mark < 60):
            suggestions[subject] = platform_names[subject]

    # Final message
    if status == "Pass":
        message = f"✅ Great job! You passed with {percentage}%. Keep pushing to improve your weaker subjects."
    else:
        message = f"❌ You failed with {percentage}%. Focus on the subjects below to improve your performance."

    # Prepare scores for chart
    scores = dict(zip(subjects, inputs))

    return render_template('result.html',
                           result=message,
                           scores=scores,
                           suggestions=suggestions,
                           percentage=percentage,
                           status=status)

if __name__ == '__main__':
    app.run(debug=True)