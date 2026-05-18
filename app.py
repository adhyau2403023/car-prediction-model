from flask import Flask
from flask import render_template
from flask import request

import pickle
import numpy as np


# Create Flask app
app = Flask(__name__)


# Load trained model
model = pickle.load(open('model.pkl', 'rb'))


# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    present_price = float(request.form['present_price'])

    kms_driven = int(request.form['kms_driven'])

    owner = int(request.form['owner'])

    age = int(request.form['age'])

    fuel_diesel = int(request.form['fuel_diesel'])

    fuel_petrol = int(request.form['fuel_petrol'])

    seller_individual = int(request.form['seller_individual'])

    transmission_manual = int(request.form['transmission_manual'])


    features = np.array([[

        present_price,
        kms_driven,
        owner,
        age,
        fuel_diesel,
        fuel_petrol,
        seller_individual,
        transmission_manual

    ]])


    prediction = model.predict(features)


    output = round(prediction[0], 2)


    return render_template(
        'index.html',
        prediction_text=f'Predicted Car Price: {output} Lakhs'
    )


# Run App
if __name__ == '__main__':
    app.run(debug=True)