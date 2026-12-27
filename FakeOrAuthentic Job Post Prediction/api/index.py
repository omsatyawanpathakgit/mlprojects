
import os
import sys
import __main__
import joblib
import pandas as pd

from flask import Flask, render_template, request


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "fake_job_detection_model.pkl"
)

FRONTEND_DIR = os.path.join(
    BASE_DIR,
    "frontend"
)


# --------------------------------------------------
# IMPORT CUSTOM PREPROCESSING FUNCTION
# --------------------------------------------------

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from preprocessing import prepare_raw_data

# The notebook saved this function as __main__.prepare_raw_data.
# Register it before loading the exported pipeline.

__main__.prepare_raw_data = prepare_raw_data


# --------------------------------------------------
# LOAD EXPORTED ML PIPELINE
# --------------------------------------------------

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")

except Exception as e:
    raise RuntimeError(
        f"Could not load the ML model: {e}"
    ) from e


# --------------------------------------------------
# FLASK APPLICATION
# --------------------------------------------------

app = Flask(
    __name__,
    template_folder=FRONTEND_DIR,
    static_folder=FRONTEND_DIR,
    static_url_path="/assets"
)


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:

            # --------------------------------------
            # GET RAW INPUT FEATURES FROM HTML FORM
            # --------------------------------------

            single_data = pd.DataFrame({

                # Text features
                "title": [
                    request.form.get("title", "")
                ],

                "company_profile": [
                    request.form.get("company_profile", "")
                ],

                "description": [
                    request.form.get("description", "")
                ],

                "requirements": [
                    request.form.get("requirements", "")
                ],

                "benefits": [
                    request.form.get("benefits", "")
                ],


                # Categorical features
                "location": [
                    request.form.get("location", "")
                ],

                "department": [
                    request.form.get("department", "")
                ],

                "salary_range": [
                    request.form.get("salary_range", "")
                ],

                "employment_type": [
                    request.form.get("employment_type", "")
                ],

                "required_experience": [
                    request.form.get("required_experience", "")
                ],

                "required_education": [
                    request.form.get("required_education", "")
                ],

                "industry": [
                    request.form.get("industry", "")
                ],

                "function": [
                    request.form.get("function", "")
                ],


                # Numerical / binary features
                "telecommuting": [
                    int(request.form.get("telecommuting", 0))
                ],

                "has_company_logo": [
                    int(request.form.get("has_company_logo", 0))
                ],

                "has_questions": [
                    int(request.form.get("has_questions", 0))
                ]

            })


            # --------------------------------------
            # PREDICTION
            # --------------------------------------

            # The exported pipeline handles all preprocessing.
            result = model.predict(single_data)

            prediction = (
                "Fraudulent Job Posting"
                if result[0] == 1
                else "Genuine Job Posting"
            )


        except ValueError as e:

            error = f"Invalid input: {e}"

        except Exception as e:

            error = f"Prediction error: {e}"


    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )
