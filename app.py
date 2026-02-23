from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        day_name = request.form['day_name']
        brand = request.form['brand']
        payment_method = request.form['payment_method']
        price_per_unit = float(request.form['price_per_unit'])
        customer_age = float(request.form['customer_age'])
        customer_ratings = float(request.form['customer_ratings'])
        total_price = float(request.form['total_price'])

        # Encoding (Match your model training encoding)
        day_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6}
        brand_map = {'Samsung': 0, 'Apple': 1, 'OnePlus': 2, 'Xiaomi': 3}
        payment_map = {'Cash': 0, 'Card': 1, 'UPI': 2}

        # Prepare feature array
        features = np.array([[
            day_map.get(day_name, 0),
            brand_map.get(brand, 0),
            payment_map.get(payment_method, 0),
            price_per_unit,
            customer_age,
            customer_ratings,
            total_price
        ]])

        # Predict
        prediction = model.predict(features)[0]
        prediction = round(prediction, 2)

        return render_template('index.html', prediction_text=f"Predicted Units Sold: {prediction}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
