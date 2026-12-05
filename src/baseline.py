import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

res = pd.read_csv("data/processed/resumes.csv")
jobs = pd.read_csv("data/processed/jobs.csv")

vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000)
vec.fit(pd.concat([res["clean"], jobs["clean"]]))

sim = cosine_similarity(vec.transform(res["clean"]), vec.transform(jobs["clean"]))
top5 = sim.argsort(axis=1)[:, -5:][:, ::-1]

for i in range(5):
    print("Resume category:", res.iloc[i]["Category"])
    for j in top5[i]:
        print("   ", round(sim[i][j], 3), jobs.iloc[j]["title"])
    print()