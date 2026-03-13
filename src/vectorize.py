from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import pickle 
import torch 

df = pd.read_csv("data/preprocessed_data/final_data.csv")

# Intialize model 
print("Intializing model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model intialized")

embeddings = model.encode(
    df["metadata"].tolist(),
    batch_size=128,
    show_progress_bar=True,
    convert_to_numpy=True,
    device="cuda" if torch.cuda.is_available() else "cpu"
)
# Save Artificats
np.save("models/embeddings.npy", embeddings)

# Save dataframe
with open("models/movie_db.pkl", "wb") as f:
    pickle.dump(df, f)

print("Artifacts saved")