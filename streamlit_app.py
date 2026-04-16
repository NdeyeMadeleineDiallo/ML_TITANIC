import streamlit as st
import joblib
import pandas as pd

# Charger le modèle
model = joblib.load("pipeline_titanic_v1.pkl")

st.set_page_config(page_title="Titanic Prediction App", layout="centered")

st.markdown("""
    <div style="
    background-color:#fb2398;
    padding:20px;
    border-radius:12px;
    text-align:center;
    color:white;
    ">
        <h1 style="margin:0;">🚢 Titanic Survival Predictor</h1>
        <p style="margin:0; font-size:18px;">
            Interface simple de prédiction de survie
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("")
st.subheader("Entrer les caractéristiques du passager")

# Champs utilisateur
Pclass = st.selectbox("Classe du passager (Pclass)", [1, 2, 3])
Age = st.number_input("Âge", min_value=0, max_value=100, value=30)
SibSp = st.number_input("Nombre de frères/soeurs ou conjoint à bord (SibSp)", min_value=0, max_value=10, value=0)
Parch = st.number_input("Nombre de parents/enfants à bord (Parch)", min_value=0, max_value=10, value=0)
Fare = st.number_input("Tarif payé (Fare)", min_value=0.0, value=50.0)

Sex = st.selectbox("Sexe", ["Homme", "Femme"])
Embarked = st.selectbox("Port d’embarquement", ["Q", "S", "Autre"])

# Encodage manuel
Sex_male = 1 if Sex == "Homme" else 0
Embarked_Q = 1 if Embarked == "Q" else 0
Embarked_S = 1 if Embarked == "S" else 0

# Feature engineering
FamilySize = SibSp + Parch + 1
IsAlone = 1 if FamilySize == 1 else 0

# AgeGroup selon ta logique
AgeGroup_1 = 1 if 12 < Age <= 18 else 0
AgeGroup_2 = 1 if 18 < Age <= 60 else 0
AgeGroup_3 = 1 if Age > 60 else 0

# Bouton de prédiction
if st.button("Prédire"):
    input_data = pd.DataFrame([{
        "Pclass": Pclass,
        "Age": Age,
        "SibSp": SibSp,
        "Parch": Parch,
        "Fare": Fare,
        "Sex_male": Sex_male,
        "Embarked_Q": Embarked_Q,
        "Embarked_S": Embarked_S,
        "FamilySize": FamilySize,
        "IsAlone": IsAlone,
        "AgeGroup_1": AgeGroup_1,
        "AgeGroup_2": AgeGroup_2,
        "AgeGroup_3": AgeGroup_3
    }])

    # Remettre les colonnes dans le bon ordre
    input_data = input_data.reindex(columns=model.feature_names_in_, fill_value=0)

    prediction = model.predict(input_data)[0]

    st.write("### Résultat")
    if prediction == 1:
        st.success("✅ Le passager a une probabilité de survie.")
    else:
        st.error("❌ Le passager a une faible probabilité de survie.")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_data)[0][1] * 100
        st.info(f"Probabilité estimée de survie : {proba:.2f}%")