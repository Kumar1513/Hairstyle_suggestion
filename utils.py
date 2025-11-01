import os
import cv2
import numpy as np
import pandas as pd
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# 1️⃣ Extract embedding for uploaded user image
# -------------------------------
def get_face_embedding(img_path):
    try:
        embedding = DeepFace.represent(img_path=img_path, model_name="Facenet512", enforce_detection=False)
        if embedding and isinstance(embedding, list) and "embedding" in embedding[0]:
            return np.array(embedding[0]["embedding"])
        else:
            return np.array([])
    except Exception as e:
        print("Error extracting embedding:", e)
        return np.array([])

# -------------------------------
# 2️⃣ Find the best hairstyle based on similarity
# -------------------------------
def find_best_hairstyle(user_embedding, hairstyle_embeddings, metadata):
    if user_embedding.size == 0:
        return None

    user_embedding = np.array(user_embedding).reshape(1, -1)
    hairstyle_embeddings = np.array(hairstyle_embeddings)

    if hairstyle_embeddings.ndim == 1:
        hairstyle_embeddings = hairstyle_embeddings.reshape(1, -1)

    sims = cosine_similarity(user_embedding, hairstyle_embeddings)[0]
    best_idx = np.argmax(sims)
    best_match = metadata.iloc[best_idx]
    return best_match

# -------------------------------
# 3️⃣ Overlay hairstyle on face (basic compositing)
# -------------------------------
def overlay_hairstyle(face_img, hairstyle_img):
    try:
        face_h, face_w, _ = face_img.shape
        hairstyle_img = cv2.resize(hairstyle_img, (face_w, int(face_h / 2)))
        result = face_img.copy()
        result[0:hairstyle_img.shape[0], 0:hairstyle_img.shape[1]] = hairstyle_img
        return result
    except Exception as e:
        print("Overlay error:", e)
        return face_img

# -------------------------------
# 4️⃣ Generate embeddings for all hairstyles
# -------------------------------
def generate_embeddings(images_dir, output_dir):
    metadata_path = os.path.join(output_dir, "metadata.csv")
    metadata = pd.read_csv(metadata_path)

    embeddings = []
    for idx, row in metadata.iterrows():
        img_name = row["image_name"]
        img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(img_path):
            print(f"⚠️ Missing image: {img_name}")
            embeddings.append(np.zeros((512,)))
            continue

        emb = get_face_embedding(img_path)
        embeddings.append(emb if emb.size > 0 else np.zeros((512,)))

    embeddings = np.array(embeddings)
    np.save(os.path.join(output_dir, "embeddings.npy"), embeddings)
    print("✅ Done! Embeddings saved to", os.path.join(output_dir, "embeddings.npy"))
