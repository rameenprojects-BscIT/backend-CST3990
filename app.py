from flask import Flask, request, jsonify
import joblib
import pandas as pd
import googlemaps
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Load trained model and feature order
model = joblib.load("final_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Load API key from environment
API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")
gmaps = googlemaps.Client(key=API_KEY)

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

def get_route_data(pickup, dropoff):
    directions = gmaps.directions(
        pickup,
        dropoff,
        mode="driving",
        departure_time="now"
    )

    if not directions:
        return None

    leg = directions[0]["legs"][0]

    distance_km = leg["distance"]["value"] / 1000
    duration_min = leg["duration"]["value"] / 60

    return {
        "distance_km": round(distance_km, 2),
        "duration_min": round(duration_min, 2)
    }

@app.route("/")
def home():
    return "Taxi Fare API Running"

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return "Use POST request with pickup and dropoff JSON data"

    data = request.json

    pickup = data.get("pickup")
    dropoff = data.get("dropoff")

    if not pickup or not dropoff:
        return jsonify({"error": "pickup and dropoff are required"}), 400

    route_data = get_route_data(pickup, dropoff)

    if route_data is None:
        return jsonify({"error": "Could not retrieve route data"}), 400

    row = {
        "Trip_Distance_km": route_data["distance_km"],
        "Passenger_Count": 1,
        "Base_Fare": 5.0,
        "Per_Km_Rate": 2.2,
        "Per_Minute_Rate": 0.5,
        "Trip_Duration_Minutes": route_data["duration_min"],

        "Day_of_Week_Weekend": 0,
        "Day_of_Week_Weekday": 1,

        "Time_of_Day_Evening": 1,
        "Time_of_Day_Morning": 0,
        "Time_of_Day_Night": 0,

        "Traffic_Conditions_Low": 0,
        "Traffic_Conditions_Medium": 1,

        "Weather_Rain": 0,
        "Weather_Snow": 0
    }

    input_data = pd.DataFrame([row])
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    base_fare = model.predict(input_data)[0]
    options = get_provider_options(base_fare)
    recommendation = get_recommendation(options)

    return jsonify({
        "pickup": pickup,
        "dropoff": dropoff,
        "distance_km": route_data["distance_km"],
        "duration_min": route_data["duration_min"],
        "base_fare": round(base_fare, 2),
        "options": options,
        "recommendation": recommendation
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)