from flask import Flask, render_template, request
import joblib

app = Flask(__name__, template_folder='frontend')

model = joblib.load("model/model_status_gizi.pkl")
scaler = joblib.load("model/scaler.pkl")
label_status = joblib.load("model/label_status.pkl")
label_gender = joblib.load("model/label_gender.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        umur = float(request.form["umur"])
        tinggi = float(request.form["tinggi"])
        gender = request.form["jenis_kelamin"]

        gender_encoded = label_gender.transform([gender])[0]
        data = scaler.transform([[umur, gender_encoded, tinggi]])
        pred = model.predict(data)

        result = label_status.inverse_transform(pred)[0]

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
