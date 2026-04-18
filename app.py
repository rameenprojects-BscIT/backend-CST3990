# Import required libraries
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import googlemaps
import os
import bcrypt
from pymongo import MongoClient
from dotenv import load_dotenv
from datetime import datetime
from bson import ObjectId
from openai import OpenAI
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from flask_cors import CORS


# Load environment variables from .env file (for API key security)
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load JWT secret key securely from environment variables
app.config["JWT_SECRET_KEY"] = os.getenv("JWT_SECRET_KEY")

# Initialize JWT manager
jwt = JWTManager(app)

# Load trained ML model and the column structure used during training
model = joblib.load("final_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Load Google Maps API key securely from environment variables
API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

# Load MongoDB connection string securely from environment variables
MONGODB_URI = os.getenv("MONGODB_URI")

# Load OpenAI API key securely from environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize Google Maps client
gmaps = googlemaps.Client(key=API_KEY)

# Initialize OpenAI client only if the API key existst his avoids crashing the server immediately 
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Initialize MongoDB client and create collections
mongo_client = MongoClient(MONGODB_URI)
db = mongo_client["roadScanner_app"]
users_collection = db["users"]

# A collection used to save confirmed ride bookings for each user
# This allows trip history to be retrieved later inside the app.
trip_history_collection = db["trip_history"]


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
        # Normalise price scores
        if max_price == min_price:
            price_score = 0
        else:
            price_score = (price_options[provider] - min_price) / (max_price - min_price)

        # Normalise ETA scores
        if max_eta == min_eta:
            eta_score = 0
        else:
            eta_score = (eta_options[provider] - min_eta) / (max_eta - min_eta)

        # Calculating the average for a balanced score considering both factors equally
        # The result is stored in the scores dictionary using provider as the key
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
            # Restrict results to UAE
            components={"country": "ae"}  
        )

        # Extract readable location descriptions
        suggestions = []
        for place in places:
            suggestions.append(place["description"])

        return suggestions

    except Exception as e:
        print("Autocomplete error:", e)
        return []


# Function to convert trip history MongoDB documents into clean JSON-safe objects
# This removes MongoDB-specific ObjectId values
def format_trip_history(trip):
    return {
        "id": str(trip["_id"]),
        "user_email": trip["user_email"],
        "pickup": trip["pickup"],
        "dropoff": trip["dropoff"],
        "provider": trip["provider"],
        "price": trip["price"],
        "eta": trip["eta"],
        "payment_method": trip["payment_method"],
        "arrival_time": trip["arrival_time"],
        "status": trip.get("status", "confirmed"),
        "booked_at": trip["booked_at"].isoformat() if isinstance(trip["booked_at"], datetime) else trip["booked_at"]
    }


# Home route (basic test endpoint)
# @app.route defines the API endpoint URL
@app.route("/")
def home():
    return "Taxi Fare API Running"


# Signup endpoint
@app.route("/signup", methods=["POST"])
def signup():

    # Get JSON data from request
    data = request.json

    name = data.get("name")
    email = data.get("email")
    password = data.get("password")
    security_answer = data.get("security_answer")
    date_of_birth = data.get("date_of_birth")

    # Validate required inputs
    if not name or not email or not password or not security_answer or not date_of_birth:
        return jsonify({"error": "name, email, password, security_answer and date_of_birth are required"}), 400

    # Normalise email for more consistent matching
    email = email.strip().lower()

    # Check if user already exists
    existing_user = users_collection.find_one({"email": email})
    if existing_user:
        return jsonify({"error": "User already exists"}), 400

    # Hash password before storing in database
    hashed_password = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

    # Store security answer in lowercase for consistent comparison later
    security_answer = security_answer.strip().lower()

    # Insert new user into MongoDB
    users_collection.insert_one({
        "name": name.strip(),
        "email": email,
        "password": hashed_password,
        "security_question": "What is a word you will easily remember?",
        "security_answer": security_answer,
        "date_of_birth": date_of_birth.strip()
    })

    return jsonify({"message": "Signup successful"}), 201


# Login endpoint
@app.route("/login", methods=["POST"])
def login():

    # Get JSON data from request
    data = request.json

    email = data.get("email")
    password = data.get("password")

    # Validate required inputs
    if not email or not password:
        return jsonify({"error": "email and password are required"}), 400

    # Normalise email before checking database
    email = email.strip().lower()

    # Check if user exists
    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "Invalid email or password"}), 401

    # Compare entered password with stored hashed password
    if not bcrypt.checkpw(password.encode("utf-8"), user["password"]):
        return jsonify({"error": "Invalid email or password"}), 401

    
    # Used create_access_token() function to create a secure token (in Json Web Token format)
    # Using the identity=email storing the user’s email inside the token as their identity
    access_token = create_access_token(identity=email)

    return jsonify({
        "message": "Login successful",
        "access_token": access_token,
        "user": {
            "name": user["name"],
            "email": user["email"]
        }
    }), 200


# Forgot password details endpoint
@app.route("/forgot-password-details", methods=["POST"])
def forgot_password_details():

    # Get JSON data from request
    data = request.json

    email = data.get("email")

    # Validate required input
    if not email:
        return jsonify({"error": "email is required"}), 400

    # Normalise email before lookup
    email = email.strip().lower()

    # Check if user exists
    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "User not found"}), 404

    # Return question for the matching user
    # Date of birth is also required later as an extra identity check
    return jsonify({
        "security_question": user.get("security_question", "What is a word you will easily remember?"),
        "tip": "Tip: use something only you would know"
    }), 200


# Reset password endpoint
@app.route("/reset-password", methods=["POST"])
def reset_password():

    # Get JSON data from request
    data = request.json

    email = data.get("email")
    security_answer = data.get("security_answer")
    date_of_birth = data.get("date_of_birth")
    new_password = data.get("new_password")

    # Validate required inputs
    if not email or not security_answer or not date_of_birth or not new_password:
        return jsonify({"error": "email, security_answer, date_of_birth and new_password are required"}), 400

    # Normalise email before lookup
    email = email.strip().lower()

    # Check if user exists
    user = users_collection.find_one({"email": email})
    if not user:
        return jsonify({"error": "User not found"}), 404

    # Verify date of birth first
    if user.get("date_of_birth") != date_of_birth.strip():
        return jsonify({"error": "Recovery details do not match"}), 401

    # Compare security answer
    if user.get("security_answer") != security_answer.strip().lower():
        return jsonify({"error": "Recovery details do not match"}), 401

    # Hash the new password before storing
    hashed_new_password = bcrypt.hashpw(new_password.encode("utf-8"), bcrypt.gensalt())

    # Update the password in MongoDB
    users_collection.update_one(
        {"email": email},
        {"$set": {"password": hashed_new_password}}
    )

    return jsonify({"message": "Password reset successful"}), 200


# Protected profile endpoint
@app.route("/profile", methods=["GET"])
@jwt_required()
def profile():
    # Get current user identity from JWT token
    current_user_email = get_jwt_identity()

    # Find the user in the database
    user = users_collection.find_one({"email": current_user_email})

    if not user:
        return jsonify({"error": "User not found"}), 404

    return jsonify({
        "message": "Protected route accessed successfully",
        "user": {
            "name": user["name"],
            "email": user["email"]
        }
    }), 200


# New protected booking endpoint
@app.route("/book-ride", methods=["POST"])
@jwt_required()
def book_ride():

    # Get current user identity from JWT token
    current_user_email = get_jwt_identity()

    # Get JSON data from request
    data = request.json

    pickup = data.get("pickup")
    dropoff = data.get("dropoff")
    provider = data.get("provider")
    price = data.get("price")
    eta = data.get("eta")
    payment_method = data.get("payment_method")
    arrival_time = data.get("arrival_time")

    # Validate required booking inputs
    if not pickup or not dropoff or not provider or price is None or eta is None or not payment_method or not arrival_time:
        return jsonify({
            "error": "pickup, dropoff, provider, price, eta, payment_method and arrival_time are required"
        }), 400

    # Build booking record
    # This acts as a saved trip history entry and represents a confirmed ride.
    booking_record = {
        "user_email": current_user_email,
        "pickup": pickup,
        "dropoff": dropoff,
        "provider": provider,
        "price": float(price),
        "eta": float(eta),
        "payment_method": payment_method,
        "arrival_time": arrival_time,
        "status": "confirmed",
        "booked_at": datetime.utcnow()
    }

    # Save confirmed ride to MongoDB so it can appear later in trip history
    insert_result = trip_history_collection.insert_one(booking_record)

    return jsonify({
        "message": "Ride booked successfully",
        "booking": {
            "id": str(insert_result.inserted_id),
            "pickup": booking_record["pickup"],
            "dropoff": booking_record["dropoff"],
            "provider": booking_record["provider"],
            "price": booking_record["price"],
            "eta": booking_record["eta"],
            "payment_method": booking_record["payment_method"],
            "arrival_time": booking_record["arrival_time"],
            "status": booking_record["status"],
            "booked_at": booking_record["booked_at"].isoformat()
        }
    }), 201


# protectded cancel booking endpoint
# @app.route defines the API endpoint URL and HTTP method (PUT is used for updating existing data)
@app.route("/cancel-booking/<booking_id>", methods=["PUT"])

# @jwt_required ensures that only authenticated users can access this endpoint.
# The request must include a valid JWT token in the Authorization header.
@jwt_required()
def cancel_booking(booking_id):

    # Get current user identity (email) from JWT token
    # This allows us to ensure users can only cancel their own bookings
    current_user_email = get_jwt_identity()

    try:
        # Find the booking only if it belongs to the logged-in user
        booking = trip_history_collection.find_one({
            "_id": ObjectId(booking_id),
            "user_email": current_user_email
        })

        # Return error if booking does not exist
        if not booking:
            return jsonify({"error": "Booking not found"}), 404

        # Prevent repeated cancellation of the same booking
        if booking.get("status") == "cancelled":
            return jsonify({"error": "Booking is already cancelled"}), 400

        # Update booking status to cancelled
        # This simulates cancelling the ride before it has taken place
        trip_history_collection.update_one(
            {"_id": ObjectId(booking_id)},
            {"$set": {"status": "cancelled"}}
        )

        # Return a simple success message for all payment types
        return jsonify({
            "message": "Booking cancelled successfully.",
            "booking_id": booking_id,
            "updated_status": "cancelled"
        }), 200
    # Catches any error and display the error information using e
    except Exception as e:
        print("Cancel Booking Error:", e)
        return jsonify({"error": "Could not cancel booking"}), 500


# New protected trip history endpoint
@app.route("/trip-history", methods=["GET"])
@jwt_required()
def trip_history():

    # Get current user identity from JWT token
    current_user_email = get_jwt_identity()

    # Find trip history records only for the logged-in user
    # Newest bookings are returned first so the most recent trips appear at the top.
    trips = trip_history_collection.find(
        {"user_email": current_user_email}
    ).sort("booked_at", -1)

    # Convert MongoDB documents to JSON-safe format
    # Creates a list of formatted trip records by applying format_trip_history to each trip in trips
    formatted_trips = [format_trip_history(trip) for trip in trips]

    return jsonify({
        "message": "Trip history retrieved successfully",
        "trip_history": formatted_trips
    }), 200


# Chatbot endpoint
@app.route("/chat", methods=["POST"])
def chat():

    # Stop early if OpenAI key is missing
    if not client:
        return jsonify({"error": "OpenAI API key is not configured"}), 500

    # Get JSON data from request
    data = request.json

    user_message = data.get("message")
    trip_data = data.get("trip_data", {})

    # Validate required input
    if not user_message:
        return jsonify({"error": "message is required"}), 400

    try:
        # The system prompt defines the chatbot's role, tone, and boundaries.
        # It keeps the chatbot focused on RoadScanner features and helps prevent
        # inaccurate guessing when the app has not yet provided trip data.
        system_prompt = """
        You are a helpful assistant for RoadScanner, a taxi comparison application.

        Your role:
        - Explain fare comparison, ETA, route results, and recommendation logic clearly
        - Answer only questions related to taxi booking, fare comparison, travel time, ETA, and ride recommendations
        - Use the provided trip data when relevant
        - Keep answers concise, simple, and user-friendly

        Rules:
        - If trip data is available, use it to answer accurately
        - If NO trip data is available:
        - Ask the user to enter pickup and drop-off locations in the app
        - Explain that prices and ETA depend on distance, traffic conditions, and base fare
        - Do NOT guess any price or ETA values

        Recommendation logic:
        - "Best overall" = balance between price and ETA
        - "Cheapest" = lowest price
        - "Fastest" = lowest ETA
        """

        # If no trip data exists yet, tell the model clearly so it guides the user
        # instead of inventing a fare, ETA, or recommendation.
        if not trip_data:
            # Initialising a multi-line formatted string (f-string) to build a dynamic user prompt
            user_prompt = f"""
            No trip data is currently available.

            User question:
            {user_message}
            """
        else:
            # This prompt includes the current comparison result from the app.
            # It allows the chatbot to explain the actual fare, ETA, and recommendation
            # produced by the system for the user's active trip.
            user_prompt = f"""
            Current trip data:
            {trip_data}

            User question:
            {user_message}
            """

        # Send prompt to OpenAI model
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            # Temperature controls how creative or random the AI responses are.
            # used 0.4 as lower values(e.g., 0.2–0.4) make responses more focused, consistent, and predictable
            temperature=0.4
        )

        # The response from OpenAI contains a list of possible outputs called "choices"
        # select the first response using [0], which represents the best/most relevant answer
        # "message.content" extracts the actual text reply generated by the chatbot 
        reply = response.choices[0].message.content

        return jsonify({"reply": reply}), 200

    except Exception as e:
        print("Chatbot Error:", repr(e))
        return jsonify({"error": str(e)}), 500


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

        # Using the traffic-aware ETA so prediction reflects real road conditions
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

    # Converted the input dictionary into a pandas DataFrame using pd.DataFrame() so it matches the model input format
    input_data = pd.DataFrame([row])

    # Using .reindex() to align the input columns with the model’s training columns and fill missing values with 0
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    # Using the model’s .predict() function to generate the fare prediction and extract the first value using [0]
    base_fare = model.predict(input_data)[0]

    # Calling the get_provider_options() function to generate simulated prices for different taxi providers
    price_options = get_provider_options(base_fare)

    # Using route_data and pass traffic-based ETA into get_eta_options() to simulate provider-specific travel times
    eta_options = get_eta_options(route_data["eta_in_traffic_min"])

    # Calling the get_recommendations() function to determine the cheapest, fastest, and best overall ride options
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
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)