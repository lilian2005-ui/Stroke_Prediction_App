import streamlit as st
import pandas as pd
import joblib

# Loading 
bmi_mapper = joblib.load("bmi_mapper.pkl")
glucose_mapper = joblib.load("avg_glucose_mapper.pkl")
preprocessor = joblib.load("preprocessor.pkl")
voting_model = joblib.load("voting_model.pkl")

st.set_page_config(page_title= "Stroke Risk")
st.title("Stroke Risk Prediction System🧠")
st.write("using advanced votion classification")

with st.form("Prediction Form"):
    col1 , col2 = st.columns(2)
    with col1 :
        gender = st.selectbox("Gender" , ["Female" , "Male"])
        age = st.number_input("Age" , min_value=1 , max_value=100 , value=30)
        evermarried = st.selectbox("Ever Married" , ["Yes", "No"])
        workType = st.selectbox("Work type" , ["Private" , "Self-employed" , "children" , "Govt_job" , "Never_worked"])
        ResidenceType = st.selectbox("Residence type" , ["Urban" , "Rural"])

    with col2 :
        hypertension = st.selectbox("hypertension (High Blood Pressure ?)" , ["No","Yes"])
        heart_disease = st.selectbox("Heart Disease"  , ["No" , "Yes"])
        glucose = st.selectbox("Glucose Status" , ["Normal" , "Pred" , "Diabetes"])
        bmi = st.selectbox("BMI" , ['UnderWeight', 'Normal Weight' ,  'OverWeight', 'OBESE'])
        smoking = st.selectbox('Smoking Status' , ["never smoked", "smokes"])
    
    submit = st.form_submit_button("🔍Predict Stroke Risk" , use_container_width=True)

if submit:
    hypertension = 0 if hypertension == "No" else 1
    heart_disease = 0 if heart_disease == "No" else 1

    glucose = glucose_mapper[glucose]
    bmi = bmi_mapper[bmi]

    input_values = pd.DataFrame([
        {
            "age" : age , 
            "gender" : gender ,
            "hypertension" : hypertension , 
            "heart_disease" : heart_disease ,
            "ever_married" : evermarried , 
            "work_type" : workType , 
            "Residence_type" :  ResidenceType , 
            "avg_glucose_level" : glucose , 
            "bmi" : bmi , 
            "smoking_status" : smoking
        }
    ])

    processed_input = preprocessor.transform(input_values)
    prediction = voting_model.predict(processed_input)[0]
    prediction_proba = voting_model.predict_proba(processed_input)[0][1]
    
    if prediction == 1:
        st.error(f"High Stroke Risk (Probability for stroke risk : {prediction_proba : .2f})")
        st.warning("Please consult a medical professional immediatly! 🚨")
    else :
        st.success(f"Low Stroke Risk (Probability for stroke risk : {prediction_proba : .2f})")
        st.info("Keep maintaining a healthy Lifestyle! ✅")

with st.sidebar:
    st.image("image.jfif")
    st.title("About")
    st.markdown("This System predicts stroke risk using Machine Learning. "
            "Based on Health indicators." )
    st.markdown("# Dataset Info 📝:")
    st.write("## - Records : 5000+")
    st.write("## - Features : 11")
    st.write("## - Target : Stroke Risk")
 