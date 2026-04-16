from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("pipeline_titanic_v1.pkl")

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "API Titanic active",
        "usage": "Envoyer une requête POST sur /predict"
    })

@app.route("/features", methods=["GET"])
def features():
    return jsonify({"features": list(model.feature_names_in_)})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        df_input = pd.DataFrame([data])

        # Réordonner les colonnes comme à l'entraînement
        df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

        prediction = model.predict(df_input)[0]

        # si disponible, retourner aussi la probabilité
        response = {"prediction": int(prediction)}

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(df_input)[0][1]
            response["probabilite_survie"] = float(proba)

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)