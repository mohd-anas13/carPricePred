from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model & preprocessor
model = joblib.load("xgboost_car_price_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    prediction = None  # default value
    brand = ""         # default value
    model_name = ""
    variant = ""
    manu_year = ""
    driven_km = ""
    fuel = ""
    owner_type = ""
    location = ""
    if request.method == "POST":
        brand = request.form["brand"]
        model_name = request.form["model_name"]
        variant = request.form["variant"]
        manu_year = int(request.form["manu_year"])
        driven_km = int(request.form["driven_km"])
        fuel = request.form["fuel"]
        owner_type = request.form["owner_type"]
        location = request.form["location"]

        # === Feature Engineering (same as training) ===
        car_age = 2025 - manu_year
        km_per_year = driven_km / (car_age if car_age > 0 else 1)

        is_amt = 1 if "AMT" in variant.upper() else 0
        is_cng = 1 if "CNG" in variant.upper() else 0
        is_diesel = 1 if "DIESEL" in variant.upper() else 0
        is_lxi = 1 if "LXI" in variant.upper() else 0
        is_vxi = 1 if "VXI" in variant.upper() else 0
        is_zxi = 1 if "ZXI" in variant.upper() else 0

        owner_mapping = {
            'First Owner': 1,
            'Second Owner': 2,
            'Third Owner': 3,
            'Fourth Owner': 4,
        }
        owner_num = owner_mapping.get(owner_type, 1)

        # === Prepare DataFrame with exact training columns ===
        input_df = pd.DataFrame([{
            'Brand': brand,
            'Model': model_name,
            'Varient': variant,  # spelling same as training
            'Manufacture Year': manu_year,
            'Driven Kilometers': driven_km,
            'Fuel': fuel,
            'Number of Owner': owner_type,
            'Location': location,
            'Car_Age': car_age,
            'KM_per_year': km_per_year,
            'is_AMT': is_amt,
            'is_CNG': is_cng,
            'is_Diesel': is_diesel,
            'is_LXI': is_lxi,
            'is_VXI': is_vxi,
            'is_ZXI': is_zxi,
            'Owner_Num': owner_num
        }])

        # === Transform & Predict ===
        input_encoded = preprocessor.transform(input_df)
        pred = model.predict(input_encoded)[0]
        prediction = f"₹{pred:,.2f}"

    return render_template("index.html", prediction=prediction, brand=brand, model_name=model_name, variant=variant, manu_year=manu_year, driven_km=driven_km, fuel=fuel, owner_type=owner_type, location=location)

if __name__ == "__main__":
    app.run(debug=True)
