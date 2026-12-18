import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Customer Churn Predictor', page_icon='📱')
st.title('Customer Churn Predictor')
st.write('Enter a telecom customer profile to predict whether the customer may leave. Based on the UCI Iranian Churn dataset.')
try:
    model = joblib.load('model.joblib')
except FileNotFoundError:
    st.error('The saved model file is missing. Add model.joblib to the app folder.')
    st.stop()

examples = {
    'Example 1 — customer A': (2, 0, 36, 0, 1260, 39, 20, 22, 3, 1, 2, 30, 131.96),
    'Example 2 — customer B': (2, 0, 29, 0, 1963, 32, 19, 28, 3, 1, 2, 30, 155.80),
}
selected = st.selectbox('Choose an example, then edit the values if needed', list(examples))
failure, complaint, length, charge, seconds, calls, sms, distinct, age_group, tariff, status, age, value = examples[selected]
with st.form('customer'):
    a, b = st.columns(2)
    with a:
        failure = st.number_input('Call failures', min_value=0, value=failure)
        complaint = st.selectbox('Complaint recorded?', [0, 1], index=complaint, format_func=lambda x: 'Yes' if x else 'No')
        length = st.number_input('Subscription length (months)', min_value=1, value=length)
        charge = st.number_input('Charge amount (dataset code)', min_value=0, max_value=10, value=charge)
        seconds = st.number_input('Seconds of use', min_value=0, value=seconds)
        calls = st.number_input('Frequency of use (calls)', min_value=0, value=calls)
        sms = st.number_input('Frequency of SMS', min_value=0, value=sms)
    with b:
        distinct = st.number_input('Distinct called numbers', min_value=0, value=distinct)
        age_group = st.selectbox('Age group (dataset code)', [1, 2, 3, 4, 5], index=age_group - 1)
        tariff = st.selectbox('Tariff plan', [1, 2], index=tariff - 1, format_func=lambda x: 'Pay as you go' if x == 1 else 'Contractual')
        status = st.selectbox('Status', [1, 2], index=status - 1, format_func=lambda x: 'Active' if x == 1 else 'Inactive')
        age = st.number_input('Age', min_value=0, value=age)
        value = st.number_input('Customer value (dataset measure)', min_value=0.0, value=value)
    submitted = st.form_submit_button('Predict')
if submitted:
    row = {'Call Failure': failure, 'Complains': complaint, 'Subscription Length': length, 'Charge Amount': charge, 'Seconds of Use': seconds, 'Frequency of use': calls, 'Frequency of SMS': sms, 'Distinct Called Numbers': distinct, 'Age Group': age_group, 'Tariff Plan': tariff - 1, 'Status': status - 1, 'Age': age, 'Customer Value': value, 'Log Seconds of Use': np.log1p(seconds)}
    X = pd.DataFrame([row])[list(model.feature_names_in_)]
    prediction = int(model.predict(X)[0])
    if prediction:
        st.warning('Prediction: customer may leave (churn).')
    else:
        st.success('Prediction: customer may stay.')
    st.caption('This is a prediction, not a guaranteed outcome.')

st.caption('Team 50 · Model: KNN (k = 5) · Source: UCI Iranian Churn dataset')


st.divider()
st.subheader('Our Team')
st.markdown('**Mukhtarbek Daniyal** — Exploratory data analysis and model comparison')
st.markdown('**Idakhan Akzhol** — Dataset and model review, evaluation, and presentation')
st.markdown('**Khandilda Nurassyl** — Report lead, results interpretation, and error analysis')
