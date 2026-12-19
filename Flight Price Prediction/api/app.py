from flask import Flask , render_template, request
import pandas as pd
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR,"frontend"),
    static_folder=os.path.join(BASE_DIR,"frontend"),
    static_url_path="/assets"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "FlightPricePredictionModel.pkl"
)


model = joblib.load(MODEL_PATH)

@app.route("/",methods=["GET","POST"])
def home():
    prediction = None

    if request.method == "POST":
        single_data = pd.DataFrame({
        'airline': [request.form["airline"]],
        'source': [request.form["source"]],
        'destination': [request.form["destination"]],
        'total_stops': [int(request.form["total_stops"])],
        'route_airports': [int(request.form["route_airports"])],
        'additional_info': [request.form["additional_info"]],
        'journey_day': [int(request.form["journey_day"])],
        'journey_month': [int(request.form["journey_month"])],
        'journey_weekday': [int(request.form["journey_weekday"])],
        'dep_hour': [int(request.form["dep_hour"])],
        'dep_minute': [int(request.form["dep_minute"])],
        'arrival_hour': [int(request.form["arrival_hour"])],
        'arrival_minute': [int(request.form["arrival_minute"])],
        'duration_minutes': [int(request.form["duration_minutes"])],
        'is_non_stop': [int(request.form["is_non_stop"])],
        'dep_time_of_day': [request.form["dep_time_of_day"]]
        })

        prediction = model.predict(single_data)

    return render_template("index.html",prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)