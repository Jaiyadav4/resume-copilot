import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

jobs = pd.read_csv("data/processed/jobs.csv")
cv = CountVectorizer(ngram_range=(1, 2), stop_words="english", min_df=20, max_features=1500)
cv.fit(jobs["clean"])
open("terms.txt", "w", encoding="utf-8").write("\n".join(cv.get_feature_names_out()))
print("saved terms.txt")