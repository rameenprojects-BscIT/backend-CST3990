# Import required libraries
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import googlemaps
import os
from dotenv import load_dotenv

# Load environment variables from .env file (for API key security)
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Load trained ML model and the column structure used during training
model = joblib.load("final_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Load Google Maps API key securely from environment variables
API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

# Initialize Google Maps client
gmaps = googlemaps.Client(key=API_KEY)


# Function to simulate pricing for different providers
def get_provider_options(base_fare):
    return {
        "Uber Sedan": round(base_fare * 1.12, 2),
        "Uber SUV": round(base_fare * 1.35, 2),
        "Careem Sedan": round(base_fare * 1.08, 2),
        "Careem SUV": round(base_fare * 1.30, 2),
        "Taxi": round(base_fare * 0.95, 2)
    }


# Function to simulate provider-specific ETA values
def get_eta_options(base_eta):
    return {
        "Uber Sedan": round(base_eta * 0.98, 2),
        "Uber SUV": round(base_eta * 0.95, 2),
        "Careem Sedan": round(base_eta * 1.00, 2),
        "Careem SUV": round(base_eta * 0.97, 2),
        "Taxi": round(base_eta * 1.05, 2)
    }


# Function to determine the cheapest, fastest, and best overall provider
def get_recommendations(price_options, eta_options):
    # Cheapest provider is the one with the minimum fare
    cheapest_provider = min(price_options, key=price_options.get)

    # Fastest provider is the one with the minimum ETA
    fastest_provider = min(eta_options, key=eta_options.get)

    # Best overall provider balances both price and ETA
    providers = price_options.keys()

    min_price = min(price_options.values())
    max_price = max(price_options.values())
    min_eta = min(eta_options.values())
    max_eta = max(eta_options.values())

    scores = {}

    for provider in providers:
        # Normalize price scores
        if max_price == min_price:
            price_score = 0
        else:
            price_score = (price_options[provider] - min_price) / (max_price - min_price)

        # Normalize ETA scores
        if max_eta == min_eta:
            eta_score = 0
        else:
            eta_score = (eta_options[provider] - min_eta) / (max_eta - min_eta)

        # Lower combined score means better balance
        scores[provider] = (price_score + eta_score) / 2

    best_provider = min(scores, key=scores.get)

    return {
        "cheapest": {
            "provider": cheapest_provider,
            "price": price_options[cheapest_provider],
            "eta": eta_options[cheapest_provider]
        },
        "fastest": {
            "provider": fastest_provider,
            "price": price_options[fastest_provider],
            "eta": eta_options[fastest_provider]
        },
        "best_overall": {
            "provider": best_provider,
            "price": price_options[best_provider],
            "eta": eta_options[best_provider]
        }
    }


# Function to get real-world route data from Google Maps
def get_route_data(pickup, dropoff):

    # Call Google Directions API
    directions = gmaps.directions(
        pickup,
        dropoff,
        mode="driving",
        departure_time="now"
    )

    # If no route is found, return None
    if not directions:
        return None

    # Extract first route and its first leg
    leg = directions[0]["legs"][0]

    # Convert distance from meters to kilometers
    distance_km = leg["distance"]["value"] / 1000

    # Convert normal duration from seconds to minutes
    duration_min = leg["duration"]["value"] / 60

    # Extract traffic-aware ETA if available
    # This reflects current road congestion and live traffic conditions
    if "duration_in_traffic" in leg:
        eta_in_traffic_min = leg["duration_in_traffic"]["value"] / 60
    else:
        # Fallback to normal duration if traffic value is unavailable
        eta_in_traffic_min = duration_min

    return {
        "distance_km": round(distance_km, 2),
        "duration_min": round(duration_min, 2),
        "eta_in_traffic_min": round(eta_in_traffic_min, 2)
    }


# Function to get autocomplete suggestions using Google Places API
def get_place_suggestions(query):
    try:
        # Call Places Autocomplete API
        places = gmaps.places_autocomplete(
            input_text=query,
            components={"country": "ae"}  # Restrict results to UAE
        )

        # Extract readable location descriptions
        suggestions = []
        for place in places:
            suggestions.append(place["description"])

        return suggestions

    except Exception as e:
        print("Autocomplete error:", e)
        return []


# Home route (basic test endpoint)
@app.route("/")
def home():
    return "Taxi Fare API Running"


# Autocomplete endpoint
@app.route("/autocomplete", methods=["GET"])
def autocomplete():

    # Get query from URL parameter
    query = request.args.get("query")

    # If no query provided, return empty list
    if not query:
        return jsonify([])

    # Get suggestions from helper function
    suggestions = get_place_suggestions(query)

    return jsonify(suggestions)


# Prediction endpoint
@app.route("/predict", methods=["GET", "POST"])
def predict():

    # If accessed via browser, show instruction
    if request.method == "GET":
        return "Use POST request with pickup and dropoff JSON data"

    # Get JSON data from request
    data = request.json

    pickup = data.get("pickup")
    dropoff = data.get("dropoff")

    # Validate required inputs
    if not pickup or not dropoff:
        return jsonify({"error": "pickup and dropoff are required"}), 400

    # Get route data from Google Maps
    route_data = get_route_data(pickup, dropoff)

    # Handle case where route could not be found
    if route_data is None:
        return jsonify({"error": "Could not retrieve route data"}), 400

    # Build input row for ML model
    row = {
        "Trip_Distance_km": route_data["distance_km"],
        "Passenger_Count": 1,
        "Base_Fare": 5.0,
        "Per_Km_Rate": 2.2,
        "Per_Minute_Rate": 0.5,

        # Use traffic-aware ETA so prediction reflects real road conditions
        "Trip_Duration_Minutes": route_data["eta_in_traffic_min"],

        # Encoded categorical features (based on training dataset)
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

    # Convert input into DataFrame
    input_data = pd.DataFrame([row])

    # Ensure column order matches training data
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    # Predict base fare using trained model
    base_fare = model.predict(input_data)[0]

    # Generate simulated provider prices
    price_options = get_provider_options(base_fare)

    # Generate simulated provider-specific ETA values
    eta_options = get_eta_options(route_data["eta_in_traffic_min"])

    # Get cheapest, fastest, and best overall recommendations
    recommendation = get_recommendations(price_options, eta_options)

    # Return final response as JSON
    return jsonify({
        "pickup": pickup,
        "dropoff": dropoff,
        "distance_km": route_data["distance_km"],
        "duration_min": route_data["duration_min"],
        "eta_in_traffic_min": route_data["eta_in_traffic_min"],
        "base_fare": round(base_fare, 2),
        "price_options": price_options,
        "eta_options": eta_options,
        "recommendation": recommendation
    })


# Run Flask app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)