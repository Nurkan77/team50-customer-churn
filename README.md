# Team 50 — Customer Churn Predictor

Streamlit app for a saved KNN model (k=5). The model was recreated from the team's Week 3 code using the UCI Iranian Churn dataset and an 80/20 stratified split with seed 42. It includes a fitted scaler and does not retrain on app launch.

Verified held-out test results: accuracy 0.954; churn precision 0.889, recall 0.808 and F1 0.847 (630 records). Some test profiles exactly matched training profiles, so performance on new profiles may be lower.

## Local backup

Install the packages in `requirements.txt`, using Python 3.14 (the version used for validation). Run `streamlit run app.py` from this directory. Test both examples.

## Deployment

Upload `app.py`, `model.joblib`, `requirements.txt` and this README to a GitHub repository. In Streamlit Community Cloud select the repository and `app.py`, select Python 3.14 in advanced settings, and deploy. If Python 3.14 is unavailable, the deployment environment and package compatibility must be checked before use. Test the public link without login on a phone. Submit the link to the teacher.

`train_model.py` and `iranian_churn.csv` reproduce the model; they are not required for inference. The dataset is UCI Iranian Churn, https://doi.org/10.24432/C5JW3Z, CC BY 4.0.
