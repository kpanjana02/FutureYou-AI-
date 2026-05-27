from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open('model/career_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    creativity = int(request.form['creativity'])
    leadership = int(request.form['leadership'])
    stress = int(request.form['stress'])
    coding = int(request.form['coding'])
    communication = int(request.form['communication'])

    # Prepare input for model
    features = np.array([[creativity, leadership, stress, coding, communication]])

    # Predict career
    prediction = model.predict(features)[0]

    return render_template(
        'result.html',
        prediction=prediction,
        creativity=creativity,
        leadership=leadership
    )

if __name__ == '__main__':
    app.run(debug=True)