import requests
import streamlit as st
from PIL import Image
import os

API_URL = "http://backend-api:8000/predict"


st.set_page_config(page_title="MNIST Digit Classifier")

st.title("MNIST Digit Classifier")
st.write("Upload one or more images to classify handwritten digits.")

uploaded_files = st.file_uploader(
    "Choose image(s)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    cols = st.columns(3)

    for i, uploaded_file in enumerate(uploaded_files):
        image = Image.open(uploaded_file)

        with cols[i % 3]:
            st.image(image, caption=uploaded_file.name, use_container_width=True)

            uploaded_file.seek(0)

            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file,
                    uploaded_file.type,
                )
            }

            try:
                response = requests.post(API_URL, files=files)
                response.raise_for_status()

                digit = response.json()["digit"]
                st.success(f"Prediction: {digit}")

            except Exception as e:
                st.error(str(e))

