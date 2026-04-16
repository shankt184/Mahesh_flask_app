from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = [float(x) for x in request.form.values()]
    final_input = np.array([data])
    prediction = model.predict(final_input)
    output = ['Setosa', 'Versicolor', 'Virginica'][prediction[0]]
    return render_template('result.html', prediction_text=output)

if __name__ == "__main__":        # ← ADD THIS
    app.run(debug=True)           # ← AND THIS