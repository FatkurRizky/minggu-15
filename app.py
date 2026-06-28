import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# try:
#     cek_path = os.listdir(BASE_DIR)
#     print(f"File yang ada di dalam folder: {cek_path}")

# except FileNotFoundError:
#     print("File tidak di temukan")

MODEL_PATH = os.path.join(BASE_DIR, 'model_risiko_v1.joblib')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler_risiko_v1.joblib')

# print("Folder :", os.path.exists(MODEL_PATH))
# print("Folder :", os.path.exists(SCALER_PATH))

@st.cache_resource
def load_model(path_model, path_scaler):
    model_v1 = joblib.load(path_model)
    scaler_v1 = joblib.load(path_scaler)
    return model_v1, scaler_v1

def hitung_skor( suhu, getaran, scaler, model):
    data_input = np.array([[suhu, getaran]])
    sc = scaler.transform(data_input)
    hasil = model.predict(sc)
    return hasil[0]


try:
    loaded_model, loaded_scaler = load_model(MODEL_PATH, SCALER_PATH)
    print()
except FileNotFoundError:
    st.warning("File tidak ditemukan atau dihapus")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    suhu_input = st.number_input(
    label='Masukkan angka',
    value=50.0,
    step=1.0
)

with col2:
    getaran = st.number_input(
        label='Getaran',
        value=50.0,
        step=1.0
    )



st.sidebar.divider()
if st.sidebar.button("Clear cache"):
    st.cache_resource.clear()
    st.success("Berhasil membersihkan data")



if st.button("Prediksi"):
    if suhu_input > 120 or suhu_input < 10:
        st.warning("Input diluar jangkauan")
        st.info("Input suhu > 10  dan < 120")
    


    try:
        prediksi = hitung_skor(suhu_input, getaran, loaded_scaler, loaded_model)
        st.success(f"Prediksi:{prediksi:.2f}")
    
    except ValueError as e:
        st.error("Gagal memprediksi", e)



    
