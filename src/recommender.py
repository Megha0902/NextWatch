import numpy as np
import faiss
import pickle

embeddings  = np.load("models/embeddings.npy").astype(np.float32)
with open("model/movie_db.pkl", "rb") as f:
    df = pickle.load(f)

dimension = embeddings.shape[1]

faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

def get_recommendations(query_vector, k = 5):
    faiss.normalize_L2(query_vector)
    distances, indices = index.search(query_vector, k)
    return df.iloc[indices[0]]

faiss.write_index(index, "models/index.faiss")