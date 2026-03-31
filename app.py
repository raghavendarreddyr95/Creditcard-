from flask import Flask, render_template,request
import numpy as np
import pandas as pd
import joblib
import random

app=Flask(__name__)#initilizing flask

#Load model and scaler
model=joblib.load("fraud_model.pkl")
scaler=joblib.load("scale.pkl")

#Load dataset for sample generation
df=pd.read_read_csv("creditcard.csv")
X=df.drop("class",axis=1)


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict_sample")
def predict_sample():
    #Randomly select one row
    sample=X.sample(1)

    scaled_sample=scaler.transform(sample)
    prediction=model.predict(scaled_sample)
    probability=model.predict_proba(scaled_sample)[0][1]*100

    if prediction[0]==1:
        result=f"Fraud Transaction({probability:.2f}%Risk)"
    else:
        result=f"Genuine Transaction ({100-probability:.2f}%safe)"
    
    return render_template("intex.html",
                           prediction_text=result,
                           sample_values=sample.values[0])

if __name__=="__main__":
    app.run(debug=True,port=5001)
    