import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt



@st.cache_resource
def load_model(model_v1, scaler_v1):
    model_v1 = joblib.load(model_v1)
    scaler_v1 = joblib.load(scaler_v1)
    return model_v1, scaler_v1

model_v1, scaler_v1 = load_model('model_risiko_v1.joblib', 'scaler_risiko_v1.joblib')

st.sidebar("Input Kebijakan")