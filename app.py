import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Customer Churn Predictor · Team 50', page_icon='📡', layout='wide')
st.markdown('''<style>
.stApp {background:#ffffff;color:#18181b} .block-container {max-width:960px;padding-top:3.5rem;padding-bottom:3rem}
.hero {padding:12px 0 28px;border-bottom:1px solid #e4e4e7;margin-bottom:20px}
.eyebrow {font-size:11px;letter-spacing:.16em;font-weight:700;color:#71717a;text-transform:uppercase;margin-bottom:16px}
.hero h1 {font-size:clamp(2.3rem,5vw,3.4rem);letter-spacing:-.055em;color:#18181b;margin:0 0 12px;padding:0;line-height:1.1}
.hero p {max-width:650px;color:#52525b;font-size:16px;margin:0;line-height:1.65}.hero-art {display:none}
.note {font-size:13px;color:#71717a;margin:0 0 20px}.section-title {font-size:18px;font-weight:700;margin:12px 0 0;color:#27272a}
.badge {display:inline-block;background:#f4f4f5;color:#52525b;border-radius:6px;padding:6px 9px;font-size:12px;margin-right:8px}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:24px;border-bottom:1px solid #e4e4e7} [data-testid="stTabs"] [data-baseweb="tab"] {font-weight:600;color:#3f3f46}
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] > div {background:#fff;border:1px solid #e4e4e7;border-radius:10px;padding:18px}
[data-testid="stMetric"] {background:#fafafa;border:1px solid #e4e4e7;border-radius:10px;padding:16px}
.stButton > button[kind="primaryFormSubmit"], .stButton > button[kind="primary"] {background:#18181b;color:#fff;border:1px solid #18181b}
[data-testid="stForm"] label, [data-testid="stForm"] label *, [data-testid="stVerticalBlockBorderWrapper"] label, [data-testid="stVerticalBlockBorderWrapper"] label *,
[data-testid="stRadio"] label, [data-testid="stRadio"] label *, [data-testid="stRadio"] legend, [data-testid="stRadio"] legend *,
[data-testid="stMetric"], [data-testid="stMetric"] * {color:#18181b !important}
[data-testid="stMetricDelta"] * {color:#3f3f46 !important}
.footer {border-top:1px solid #e4e4e7;margin-top:36px;padding-top:20px;color:#71717a;font-size:13px;line-height:1.8}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><div class="eyebrow">● &nbsp; INTRODUCTION TO MACHINE LEARNING &nbsp; / &nbsp; TEAM 50</div><h1>Customer Churn Predictor</h1><p>Explore how K-nearest neighbours predicts whether a telecom customer may leave, using the UCI Iranian Churn dataset.</p><div class="hero-art">📡</div></div><div class="note"><b>Educational demo</b> · Predictions are estimates, not guaranteed customer outcomes.</div>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load('model.joblib')
try:
    model = load_model()
except (FileNotFoundError, ValueError) as exc:
    st.error(f'Could not load the saved model: {exc}')
    st.stop()

fields = ['Call Failure','Complains','Subscription Length','Charge Amount','Seconds of Use','Frequency of use','Frequency of SMS','Distinct Called Numbers','Age Group','Tariff Plan','Status','Age','Customer Value']
examples = {
    'Example A': dict(zip(fields,[2,0,36,0,1260,39,20,22,3,1,2,30,131.96])),
    'Example B': dict(zip(fields,[2,0,29,0,1963,32,19,28,3,1,2,30,155.8])),
}
def predict(values):
    row = values.copy()
    row['Tariff Plan'] -= 1
    row['Status'] -= 1
    row['Log Seconds of Use'] = np.log1p(row['Seconds of Use'])
    frame = pd.DataFrame([row])[list(model.feature_names_in_)]
    pred = int(model.predict(frame)[0])
    votes = int(round(float(model.predict_proba(frame)[0][1]) * 5))
    return pred, votes

def label(pred):
    return 'Customer may leave' if pred else 'Customer may stay'

if 'history' not in st.session_state:
    st.session_state.history = []

predict_tab, compare_tab, model_tab, history_tab = st.tabs(['Predict','Compare','Model','History'])
with predict_tab:
    with st.container(border=True):
        selected = st.radio('Start with an example or enter your own customer profile', ['Example A','Example B','New profile'], horizontal=True)
        st.caption('Select an example, or edit the inputs. Predictions you make are saved to History for this session.')
    values = examples['Example B' if selected == 'Example B' else 'Example A']
    with st.form('customer_form'):
        st.markdown('<div class="section-title"><span class="badge">01</span> Customer and account</div>',unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        with c1:
            age = st.number_input('Age (years)', min_value=0, max_value=120, value=values['Age'])
            age_group = st.selectbox('Age group (dataset code)', [1,2,3,4,5], index=values['Age Group']-1, help='Ordered age category from the source dataset. Set this consistently with age.')
        with c2:
            length = st.number_input('Subscription length (months)', min_value=1, value=values['Subscription Length'])
            tariff = st.selectbox('Tariff plan', [1,2], index=values['Tariff Plan']-1, format_func=lambda x:'Pay as you go' if x==1 else 'Contractual')
        with c3:
            status = st.selectbox('Account status', [1,2], index=values['Status']-1, format_func=lambda x:'Active' if x==1 else 'Inactive')
            charge = st.number_input('Charge amount (dataset code)', min_value=0, max_value=10, value=values['Charge Amount'])
        st.markdown('<div class="section-title"><span class="badge">02</span> Usage and service</div>',unsafe_allow_html=True)
        c1,c2,c3=st.columns(3)
        with c1:
            seconds=st.number_input('Seconds of use',min_value=0,value=values['Seconds of Use'])
            calls=st.number_input('Frequency of use (calls)',min_value=0,value=values['Frequency of use'])
            sms=st.number_input('Frequency of SMS',min_value=0,value=values['Frequency of SMS'])
        with c2:
            distinct=st.number_input('Distinct called numbers',min_value=0,value=values['Distinct Called Numbers'])
            failure=st.number_input('Call failures',min_value=0,value=values['Call Failure'])
            complaint=st.selectbox('Complaint recorded?', [0,1], index=values['Complains'],format_func=lambda x:'Yes' if x else 'No')
        with c3:
            value=st.number_input('Customer value (dataset measure)',min_value=0.0,value=float(values['Customer Value']),step=1.0)
            st.caption('Customer value is a calculated score in the source dataset, not a currency amount.')
        submitted=st.form_submit_button('Predict customer churn',type='primary')
    if submitted:
        profile=dict(zip(fields,[failure,complaint,length,charge,seconds,calls,sms,distinct,age_group,tariff,status,age,value]))
        result,votes=predict(profile)
        st.session_state.history.insert(0,{'profile':profile,'result':result,'votes':votes,'name':selected})
        if result:
            st.warning(f'**Prediction: {label(result)}** · {votes} of 5 nearest neighbours left.')
        else:
            st.success(f'**Prediction: {label(result)}** · {votes} of 5 nearest neighbours left.')
        st.caption('The neighbour vote describes this model’s decision; it is not a guarantee.')

with compare_tab:
    st.subheader('Compare customer profiles')
    st.write('Examples A and B are fixed test profiles. Your latest prediction appears alongside them during this session.')
    profiles=[('Example A',examples['Example A']),('Example B',examples['Example B'])]
    if st.session_state.history:
        profiles.append(('Latest prediction',st.session_state.history[0]['profile']))
    cols=st.columns(len(profiles))
    for col,(name,profile) in zip(cols,profiles):
        result,votes=predict(profile)
        with col:
            st.metric(name,label(result),f'{votes} / 5 neighbours left',delta_color='off')
    comparison={name:[label(predict(profile)[0]),f'{predict(profile)[1]} / 5']+[profile[k] for k in fields] for name,profile in profiles}
    table=pd.DataFrame(comparison,index=['Prediction','Neighbours who left']+fields)
    st.dataframe(table.astype(str),width='stretch')
    st.download_button('Download comparison CSV',table.to_csv().encode('utf-8'),file_name='churn_comparison.csv',mime='text/csv')

with model_tab:
    st.subheader('Model performance')
    st.write('Held-out test results · UCI Iranian Churn · 3,150 customer records')
    a,b,c,d=st.columns(4)
    a.metric('Accuracy','95.4%');b.metric('Churn precision','88.9%');c.metric('Churn recall','80.8%');d.metric('Churn F1','84.7%')
    st.markdown('#### How the model works')
    st.write('KNN compares the customer with five nearby profiles from the training set. The majority vote determines the prediction. A fitted scaler is saved with the model, and the app does not retrain it.')
    st.write('The model was trained on 2,520 records and tested on 630. It identified 80 of 99 customers who left, missed 19, and produced 10 false alerts.')
    st.info('Limitation: 100 test profiles exactly matched a training profile. Results may be optimistic for customers with entirely new profiles.')
    st.link_button('View UCI Iranian Churn dataset','https://doi.org/10.24432/C5JW3Z')

with history_tab:
    st.subheader('Prediction history')
    st.write('Predictions are stored only in your current browser session and may disappear when the app restarts.')
    if not st.session_state.history:
        st.info('No predictions yet. Open Predict, enter a profile and click the button.')
    else:
        history=pd.DataFrame([{'Profile':r['name'],'Prediction':label(r['result']),'Neighbours who left':f"{r['votes']} / 5",**r['profile']} for r in st.session_state.history])
        st.dataframe(history,width='stretch',hide_index=True)
        st.download_button('Download history CSV',history.to_csv(index=False).encode('utf-8'),file_name='churn_history.csv',mime='text/csv')
        if st.button('Clear history'):
            st.session_state.history=[]
            st.rerun()

st.markdown('''<div class="footer"><b>Developed by Team 50</b><br>Mukhtarbek Daniyal · Idakhan Akzhol · Khandilda Nurassyl<br>Introduction to Machine Learning · Final Project · 2026</div>''',unsafe_allow_html=True)
with st.expander('Our team and contributions'):
    st.write('**Mukhtarbek Daniyal** — Exploratory data analysis and model comparison')
    st.write('**Idakhan Akzhol** — Dataset and model review, evaluation, and presentation')
    st.write('**Khandilda Nurassyl** — Report lead, results interpretation, and error analysis')
