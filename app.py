from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and training column order
model = joblib.load("final_model.pkl")
model_columns = joblib.load("model_columns.pkl")

def get_provider_options(base_fare):
    return {
        "Uber Sedan": round(base_fare * 1.12, 2),
        "Uber SUV": round(base_fare * 1.35, 2),
        "Careem Sedan": round(base_fare * 1.08, 2),
        "Careem SUV": round(base_fare * 1.30, 2),
        "Taxi": round(base_fare * 0.95, 2)
    }

def get_recommendation(options):
    best_provider = min(options, key=options.get)
    return {
        "recommended_provider": best_provider,
        "recommended_price": options[best_provider]
    }

@app.route("/")
def home():
    return "Taxi Fare API Running"

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return "Use POST request with JSON data"

    data = request.json

    # Build raw input dictionary
    row = {
        "Trip_Distance_km": data.get("Trip_Distance_km", 5),
        "Passenger_Count": data.get("Passenger_Count", 1),
        "Base_Fare": data.get("Base_Fare", 5.0),
        "Per_Km_Rate": data.get("Per_Km_Rate", 2.2),
        "Per_Minute_Rate": data.get("Per_Minute_Rate", 0.5),
        "Trip_Duration_Minutes": data.get("Trip_Duration_Minutes", 10),

        "Day_of_Week_Weekend": data.get("Day_of_Week_Weekend", 0),
        "Day_of_Week_Weekday": data.get("Day_of_Week_Weekday", 1),

        "Time_of_Day_Evening": data.get("Time_of_Day_Evening", 0),
        "Time_of_Day_Morning": data.get("Time_of_Day_Morning", 1),
        "Time_of_Day_Night": data.get("Time_of_Day_Night", 0),

        "Traffic_Conditions_Low": data.get("Traffic_Conditions_Low", 0),
        "Traffic_Conditions_Medium": data.get("Traffic_Conditions_Medium", 1),

        "Weather_Rain": data.get("Weather_Rain", 0),
        "Weather_Snow": data.get("Weather_Snow", 0)
    }

    # Convert to DataFrame
    input_data = pd.DataFrame([row])

    # Force exact training column order
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    # Predict base fare
    base_fare = model.predict(input_data)[0]

    # Generate provider pricing
    options = get_provider_options(base_fare)
    recommendation = get_recommendation(options)

    return jsonify({
        "base_fare": round(base_fare, 2),
        "options": options,
        "recommendation": recommendation
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)