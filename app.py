from flask import Flask,render_template,redirect,request,url_for
import pandas as pd
import joblib

app=Flask(__name__)

car=pd.read_csv('Cleaned_car.csv')

model = joblib.load("LinearRegressionModel.pkl")
@app.route("/")
def main():
    companies=sorted(car['company'].unique())
    car_models=sorted(car['name'].unique())
    year=sorted(car['year'].unique())
    fuel_type=sorted(car['fuel_type'].unique())
    return render_template('index.html',companies=companies,car_models=car_models,year=year,fuel_type=fuel_type)

@app.route("/predict", methods=["POST"])
def predict():

    company = request.form.get("company")
    car_model = request.form.get("car_model")
    year = int(request.form.get("year"))
    kms_driven = int(request.form.get("kms_driven"))
    fuel_type = request.form.get("fuel_type")

    # create dataframe for model
    input_df = pd.DataFrame(
        [[car_model, company, year, kms_driven, fuel_type]],
        columns=["name", "company", "year", "kms_driven", "fuel_type"]
    )

    prediction = model.predict(input_df)[0]

    companies = sorted(car['company'].unique())
    car_models = sorted(car['name'].unique())

    return render_template(
        "index.html",
        prediction_text=f"Predicted Price: ₹{int(prediction):,}",
        companies=companies,
        car_models=car_models
    )

if __name__ =="__main__":
    app.run(debug=True)

