import streamlit as st
import pandas as pd
import numpy as np
import os
from utils import get_face_embedding, find_best_hairstyle, overlay_hairstyle

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(page_title="AI Hairstyle Recommender", layout="centered")
st.title("💇‍♂️ AI Hairstyle Recommender")
st.write("Upload any face photo (selfie or portrait), and get a hairstyle that suits you best!")

# ---------------------- FILE UPLOAD ----------------------
uploaded_img = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])

if uploaded_img:
    user_img_path = os.path.join("user_image.png")
    with open(user_img_path, "wb") as f:
        f.write(uploaded_img.read())

    st.image(user_img_path, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing face and finding best hairstyle..."):
        # Step 1 — Get user face embedding
        user_embedding = get_face_embedding(user_img_path)
        if user_embedding is None:
            st.error("❌ Could not detect a clear face. Try another image.")
        else:
            # Step 2 — Load hairstyle metadata & embeddings
            metadata_path = "hairstyles/metadata_embeddings.csv"
            embeddings_path = "hairstyles/embeddings.npy"

            if not os.path.exists(metadata_path) or not os.path.exists(embeddings_path):
                st.error("⚠️ Hairstyle dataset not found. Please add your dataset first.")
            else:
                metadata = pd.read_csv(metadata_path)
                hairstyle_embeddings = np.load(embeddings_path)

                # Step 3 — Find best hairstyle
                best_style = find_best_hairstyle(user_embedding, hairstyle_embeddings, metadata)
                hairstyle_img_path = os.path.join("hairstyles", "images", best_style["image_name"])

                # Step 4 — Overlay hairstyle
                output_path = overlay_hairstyle(user_img_path, hairstyle_img_path)
                if output_path:
                    st.image(output_path, caption=f"Suggested Hairstyle: {best_style['description']}", use_column_width=True)
                else:
                    st.error("Error generating hairstyle overlay.")
