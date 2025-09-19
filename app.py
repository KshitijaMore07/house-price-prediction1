from flask import Flask, render_template, request
import pandas as pd
from joblib import load

app = Flask(__name__)
model = load("models/model.joblib")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        area_type = request.form['area_type']
        availability = request.form['availability']
        size_sqft = int(request.form['size_sqft'])
        balcony = int(request.form['balcony'])
        location = request.form['location']

        input_df = pd.DataFrame([[area_type, availability, size_sqft, balcony, location]],
                                columns=['area_type','availability','size_sqft','balcony','location'])

        prediction = model.predict(input_df)[0]
        prediction = round(float(prediction), 2)

        return render_template("index.html", prediction_text=f"Predicted Price: ₹ {prediction}")
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
