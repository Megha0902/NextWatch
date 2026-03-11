import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# load the data
movies = pd.read_csv('data/ml-32m/movies.csv')
ratings = pd.read_csv('data/ml-32m/ratings.csv')
tags = pd.read_csv('data/ml-32m/tags.csv')
links = pd.read_csv('data/ml-32m/links.csv')

print(movies.head())
print(ratings.head())
print(tags.head())
print(links.head()) 

# print the shape of the data
print(movies.shape)
print(ratings.shape)
print(tags.shape)
print(links.shape)

# print the columns of the data
print(movies.columns)
print(ratings.columns)
print(tags.columns)
print(links.columns)

# print the data types of the data
print(movies.dtypes)
print(ratings.dtypes)
print(tags.dtypes)
print(links.dtypes)

# print the missing values of the data
print(movies.isnull().sum())
print(ratings.isnull().sum())
print(tags.isnull().sum())
print(links.isnull().sum())

# Joining tag by grouping MovieId
def clean_tag(df):
    df["tag"] = df["tag"].fillna("").astype(str).str.lower()
    df["tag"] = df["tag"].str.replace(r'[^a-z0-9\s]', '', regex=True)
    df["tag"] = df["tag"].str.replace(r'\s+', ' ', regex=True)
    df["tag"] = df["tag"].str.strip()
    agg_tags = df.groupby("movieId")["tag"].apply(lambda x: " ".join(set(x))).reset_index()    # type: ignore
    return agg_tags

agg_tags = clean_tag(tags)
print(agg_tags.head())

# save the data
agg_tags.to_csv('data/preprocessed_data/agg_tags.csv', index=False)


# Merge movies and agg_tags
final_df = pd.merge(movies, agg_tags, on ="movieId", how="left")
final_df["tag"] = final_df["tag"].fillna("")
final_df["genres"] = final_df["genres"].str.replace("|", " ")
final_df["metadata"] = final_df["genres"] + " " + final_df["tag"]
final_df["metadata"] = final_df["metadata"].str.strip()

print(final_df.head())
# save the data
final_df.to_csv('data/preprocessed_data/final_data.csv', index=False)

mov_count = ratings.groupby("movieId").agg({"rating" : "count"}).reset_index()
mov_count.columns = ["movieId", "rating_count"]
mov_count  = mov_count[mov_count["rating_count"] >= 500]
print(mov_count.head())
print(mov_count.shape)

final_df = pd.merge(final_df, mov_count, on ="movieId", how="left")
final_df["rating_count"] = final_df["rating_count"].fillna(0)
print(final_df.head())
print(final_df.shape)
