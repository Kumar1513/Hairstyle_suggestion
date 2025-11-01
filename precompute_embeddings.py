import os
import numpy as np
import pandas as pd
from deepface import DeepFace

images_path = "hairstyles/images"
metadata_path = "hairstyles/metadata.csv"
embeddings_output = "hairstyles/embeddings.npy"
metadata_output = "hairstyles/metadata_embeddings.csv"

metadata = pd.read_csv(metadata_path)
embeddings = []

for idx, row in metadata.iterrows():
    img_path = os.path.join(images_path, row["image_name"])
    if not os.path.exists(img_path):
        print(f"⚠️ Missing image: {row['image_name']}")
        continue

    try:
        embedding = DeepFace.represent(img_path=img_path, model_name="Facenet512", enforce_detection=False)[0]["embedding"]
        embeddings.append(embedding)
        print(f"✅ Processed: {row['image_name']}")
    except Exception as e:
        print(f"❌ Error processing {row['image_name']}: {e}")

np.save(embeddings_output, embeddings)
metadata.to_csv(metadata_output, index=False)
print("✅ Done! Embeddings saved in hairstyles/embeddings.npy")
