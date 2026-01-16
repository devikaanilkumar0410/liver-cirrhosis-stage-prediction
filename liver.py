import streamlit as st
import pickle
from PIL import Image
with open('encoder_liver1.sav','rb') as f:
    labelencoders = pickle.load(f)
cat_cols = ['Drug', 'Sex', 'Ascites', 'Hepatomegaly', 'Spiders', 'Edema']
labelencoders = dict(zip(cat_cols, labelencoders))

scaler = pickle.load(open('scaler_liver1.sav','rb'))
model = pickle.load(open('model_liver1.sav','rb'))

st.title("🫀 Liver Cirrhosis Stage Prediction")
img = Image.open("liverimg.avif")
col1, col2, col3 = st.columns([1.5, 2, 1.5])

with col2:
    st.image(img, width=300)

Drug = st.selectbox("Drug", ["Placebo", "D-penicillamine"])
Sex = st.selectbox("Sex", ["F", "M"])
Ascites = st.selectbox("Ascites", ["N", "Y"])
Hepatomegaly = st.selectbox("Hepatomegaly", ["N", "Y"])
Spiders = st.selectbox("Spiders", ["N", "Y"])
Edema = st.selectbox("Edema", ["N", "S", "Y"])



Age = st.text_input("Age")
Bilirubin = st.text_input("Bilirubin")
Cholesterol = st.text_input("Cholesterol")
Albumin = st.text_input("Albumin")
Copper = st.text_input("Copper")
Alk_Phos = st.text_input("Alkaline Phosphatase")
SGOT = st.text_input("SGOT")
Tryglicerides = st.text_input("Triglycerides")
Platelets = st.text_input("Platelets")
Prothrombin = st.text_input("Prothrombin Time")

if st.button("Predict Stage"):
    # Encode categorical input
    drug = labelencoders['Drug'].transform([Drug])[0]
    sex = labelencoders['Sex'].transform([Sex])[0]
    ascites = labelencoders['Ascites'].transform([Ascites])[0]
    hepatomegaly = labelencoders['Hepatomegaly'].transform([Hepatomegaly])[0]
    spiders = labelencoders['Spiders'].transform([Spiders])[0]
    edema = labelencoders['Edema'].transform([Edema])[0]


    # Prepare feature vector
    features = [drug, Age, sex, ascites, hepatomegaly, spiders, edema,
                Bilirubin, Cholesterol, Albumin, Copper, Alk_Phos,
                SGOT, Tryglicerides, Platelets, Prothrombin]

    # Scale and predict
    features_scaled = scaler.transform([features])
    stage_pred = model.predict(features_scaled)[0]

    st.success(f"Predicted Liver Disease Stage: {stage_pred}")

