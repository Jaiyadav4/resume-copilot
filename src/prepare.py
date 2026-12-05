import pandas as pd, re

RES_COL = "Resume_str"
JD_COL = "description"
TITLE_COL = "title"

def clean(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|\S+@\S+", " ", t)
    t = re.sub(r"[^a-z0-9+#.\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

res = pd.read_csv("data/raw/resumes.csv")
PATTERN = r"data|machine learning|\bai\b|software|developer|python|devops|cloud|backend|frontend|full stack|analytics|nlp"
parts = []
for ch in pd.read_csv("data/raw/jobs.csv", usecols=[TITLE_COL, JD_COL], chunksize=20000):
    ch = ch.dropna(subset=[JD_COL])
    parts.append(ch[ch[TITLE_COL].str.contains(PATTERN, case=False, na=False)])
jobs = pd.concat(parts)

res = res[res["Category"].isin(["INFORMATION-TECHNOLOGY", "ENGINEERING"])]
res = res.dropna(subset=[RES_COL]).sample(min(500, len(res)), random_state=42)
jobs = jobs.sample(min(2000, len(jobs)), random_state=42)

res["clean"] = res[RES_COL].map(clean)
jobs["clean"] = jobs[JD_COL].map(clean)

res.drop(columns=["Resume_html"], errors="ignore").to_csv("data/processed/resumes.csv", index=False)
jobs.to_csv("data/processed/jobs.csv", index=False)

print("resumes:", res.shape, "jobs:", jobs.shape)
print(res["clean"].str.len().describe())
print(jobs[TITLE_COL].head(5).tolist())