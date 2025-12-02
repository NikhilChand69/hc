from flask import (
    Flask,
    render_template,
    request,
    session,
    redirect,
    url_for,
    make_response,
)
from werkzeug.utils import secure_filename
import os
import joblib
import numpy as np
import pandas as pd
from io import BytesIO
from xhtml2pdf import pisa   # pip install xhtml2pdf

# -------------------------------------------------
# Flask app setup
# -------------------------------------------------
app = Flask(__name__)
app.secret_key = "change_this_to_a_random_secret"  # needed for session storage

# -------------------------------------------------
# Paths: base folder, models folder
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "randomforestclassifier_disease.pkl")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor_disease.pkl")

# -------------------------------------------------
# Doctor recommendation data
# -------------------------------------------------
DOCTORS = [
    {
        "name": "Dr. Arvind Makker",
        "title": "Director - Cardiac Thoracic & Vascular Surgery",
        "speciality": "Cardiac Sciences, Cardiac Surgery (CTVS), Vascular Surgery, Thoracic Surgery",
        "experience": "25+ Years",
        "gender": "Male",
        "image": "doctor1.jpg",
        "profile_url": "https://www.maxhealthcare.in/doctor/dr-arvind-makker",
        "appointment_url": "https://www.maxhealthcare.in/book-an-appointment/hospital/95eb2416-3919-48a0-9a6c-75da506361c0/search/ba4a7405-0c51-49e8-8ad0-0eb46b36231b?reload=true&ts=1767162600000"
    },
    {
        "name": "Dr. Punish Sadana",
        "title": "Director - Cardiology",
        "speciality": "Cardiac Sciences, Cardiology, Interventional Cardiology, Electrophysiology",
        "experience": "21+ Years",
        "gender": "Male",
        "image": "doctor2.jpg",
        "profile_url": "https://www.maxhealthcare.in/doctor/dr-punish-sadana",
        "appointment_url": "https://www.maxhealthcare.in/book-an-appointment/hospital/95eb2416-3919-48a0-9a6c-75da506361c0/search/d197ff6e-9111-4093-9f08-d3e653362cf7?reload=true&ts=1766471400000"
    },
    {
        "name": "Dr. Preeti Sharma",
        "title": "Director - Department of Cardiac Sciences",
        "speciality": "Cardiology, Interventional Cardiology, Electrophysiology",
        "experience": "21+ Years",
        "gender": "Female",
        "image": "doctor3.jpg",
        "profile_url": "https://www.maxhealthcare.in/doctor/dr-preeti-sharma",
        "appointment_url": "https://www.maxhealthcare.in/book-an-appointment/hospital/95eb2416-3919-48a0-9a6c-75da506361c0/search/ad3c3fc4-9a17-491f-80f3-4592faf16088?reload=true&ts=1765348200000"
    },
    {
        "name": "Dr. Yogendra Singh",
        "title": "Director - Interventional Cardiology",
        "speciality": "Cardiology, Interventional Cardiology",
        "experience": "27+ Years",
        "gender": "Male",
        "image": "doctor4.jpg",
        "profile_url": "https://www.maxhealthcare.in/doctor/dr-yogendra-singh",
        "appointment_url": "https://www.maxhealthcare.in/book-an-appointment/hospital/95eb2416-3919-48a0-9a6c-75da506361c0/search/5439ce17-4062-4aa4-b85c-459e67ce723a?reload=true&ts=1765953000000"
    }
]


# -------------------------------------------------
# Model + preprocessor loading
# -------------------------------------------------

# Label that represents "disease present" in your dataset
# (Change this if in your CSV, 1 means disease and 0 means no disease)
POSITIVE_LABEL = 0

# Load trained classifier
model = joblib.load(MODEL_PATH)

# Load stored preprocessing object (scaler or pipeline)
loaded_preprocessor = joblib.load(PREPROCESSOR_PATH)

# Extract actual scaler/pipeline from dict or direct object
if isinstance(loaded_preprocessor, dict):
    if "scaler" in loaded_preprocessor:
        preprocessor = loaded_preprocessor["scaler"]
    elif "preprocessor" in loaded_preprocessor:
        preprocessor = loaded_preprocessor["preprocessor"]
    else:
        raise ValueError("Preprocessor file does not contain a valid key.")
else:
    preprocessor = loaded_preprocessor

# -------------------------------------------------
# Columns expected by the model
# -------------------------------------------------
SYMPTOM_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# -------------------------------------------------
# Precaution rules for some key parameters
# -------------------------------------------------
PRECAUTION_RULES = {
    "chol": {
        "limit": 200,
        "message": "Your cholesterol level is high. Reduce fried foods and sugar, increase fiber, and exercise regularly.",
    },
    "trestbps": {
        "limit": 130,
        "message": "Your resting blood pressure is high. Reduce salt intake, manage stress, and consider regular check-ups.",
    },
    "thalach": {
        "limit_low": 100,
        "message_low": "Your maximum heart rate is lower than expected. Try to improve cardiovascular fitness gradually.",
    },
    "oldpeak": {
        "limit": 2.0,
        "message": "High ST depression detected. This may indicate ischemia. Please consult a cardiologist.",
    },
}

# -------------------------------------------------
# Routes
# -------------------------------------------------


@app.route("/")
def index():
    """
    Display the main form page.
    """
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    1. Read form inputs
    2. Preprocess (handle sex, missing values, scaling)
    3. Run prediction + probability
    4. Build precautions and parameter status
    5. Show result and save data for PDF
    """
    symptoms = {}

    # ---------- 1. Collect inputs ----------
    for symptom in SYMPTOM_COLUMNS:
        value = request.form.get(symptom)

        if value is not None and value != "":
            if symptom == "sex":
                # Convert male/female to numeric
                symptoms[symptom] = 1.0 if value.lower() == "male" else 0.0
            else:
                try:
                    symptoms[symptom] = float(value)
                except ValueError:
                    # If user enters something non-numeric
                    return render_template(
                        "result.html",
                        prediction=f"Invalid value for {symptom}: {value}",
                    )
        else:
            # Missing value placeholder
            symptoms[symptom] = np.nan

    # ---------- 2. Create DataFrame and handle missing ----------
    symptoms_df = pd.DataFrame([symptoms], columns=SYMPTOM_COLUMNS)

    # If scaler has mean_ attribute, use it for filling missing values
    if hasattr(preprocessor, "mean_"):
        symptoms_df = symptoms_df.fillna(
            pd.Series(preprocessor.mean_, index=SYMPTOM_COLUMNS)
        )
    else:
        symptoms_df = symptoms_df.fillna(0)

    # ---------- 3. Scale / transform and predict ----------
    scaled_symptoms = preprocessor.transform(symptoms_df)

    prediction = model.predict(scaled_symptoms)
    prediction_proba = model.predict_proba(scaled_symptoms)[0]  # 1D array

    # Find probability for the "disease present" class (POSITIVE_LABEL)
    classes = list(model.classes_)
    positive_index = classes.index(POSITIVE_LABEL)
    positive_proba = float(prediction_proba[positive_index])

    # Confidence = highest class probability
    confidence = float(np.max(prediction_proba))
    confidence_threshold = 0.4  # 40%

    # Human-readable risk percentage
    heart_attack_risk = round(positive_proba * 100, 2)

    # ---------- 4. Final prediction message ----------
    if confidence < confidence_threshold:
        result = "Disease not identified: Low prediction confidence."
    elif prediction[0] == POSITIVE_LABEL:
        result = "Presence of Heart Disease"
    else:
        result = "Absence of Heart Disease"

    # ---------- 5. Precautions based on raw input ----------
    precautions = []

    if symptoms["chol"] > PRECAUTION_RULES["chol"]["limit"]:
        precautions.append(PRECAUTION_RULES["chol"]["message"])

    if symptoms["trestbps"] > PRECAUTION_RULES["trestbps"]["limit"]:
        precautions.append(PRECAUTION_RULES["trestbps"]["message"])

    if symptoms["thalach"] < PRECAUTION_RULES["thalach"]["limit_low"]:
        precautions.append(PRECAUTION_RULES["thalach"]["message_low"])

    if symptoms["oldpeak"] > PRECAUTION_RULES["oldpeak"]["limit"]:
        precautions.append(PRECAUTION_RULES["oldpeak"]["message"])

    # ---------- 6. Build parameter status table ----------
    parameter_status = []
    for col in SYMPTOM_COLUMNS:
        value = symptoms[col]
        status = "Normal"

        if col == "chol" and value > PRECAUTION_RULES["chol"]["limit"]:
            status = "High"
        elif col == "trestbps" and value > PRECAUTION_RULES["trestbps"]["limit"]:
            status = "High"
        elif col == "thalach" and value < PRECAUTION_RULES["thalach"]["limit_low"]:
            status = "Low"
        elif col == "oldpeak" and value > PRECAUTION_RULES["oldpeak"]["limit"]:
            status = "High"

        parameter_status.append(
            {
                "name": col,
                "value": value,
                "status": status,
            }
        )

    # ---------- 7. Save everything in session for PDF ----------
    session["last_report"] = {
        "prediction": result,
        "risk": heart_attack_risk,
        "precautions": precautions,
        "parameters": parameter_status,
    }

    # ---------- 8. Doctor recommendation (for now: show all) ----------
    doctors_to_show = DOCTORS

    # ---------- 9. Render result page ----------
    return render_template(
        "result.html",
        prediction=result,
        risk=heart_attack_risk,
        precautions=precautions,
        parameters=parameter_status,
        doctors=doctors_to_show,
    )


@app.route("/download_report")
def download_report():
    """
    Generate a PDF report using the last prediction stored in session.
    """
    data = session.get("last_report")

    # If user came directly without predicting
    if not data:
        return redirect(url_for("index"))

    # Render HTML for PDF
    html = render_template("report.html", **data)

    # Convert HTML → PDF
    pdf_file = BytesIO()
    pisa_status = pisa.CreatePDF(html, dest=pdf_file)

    if pisa_status.err:
        return "Error while generating PDF", 500

    pdf_file.seek(0)
    response = make_response(pdf_file.read())
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = "attachment; filename=heart_report.pdf"
    return response


# -------------------------------------------------
# Run the app
# -------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
