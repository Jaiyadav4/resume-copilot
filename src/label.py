import spacy, json, pandas as pd
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

nlp = spacy.blank("en")
skills = sorted({s.strip().lower() for s in open("skills.txt", encoding="utf-8") if s.strip()})
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
matcher.add("SKILL", [nlp.make_doc(s) for s in skills])

def label(text):
    doc = nlp.make_doc(text)
    spans = filter_spans([doc[s:e] for _, s, e in matcher(doc)])
    return {"text": text, "entities": [(sp.start_char, sp.end_char, "SKILL") for sp in spans]}

res = pd.read_csv("data/processed/resumes.csv")
jobs = pd.read_csv("data/processed/jobs.csv")
texts = list(res["clean"]) + list(jobs["clean"].head(500))
data = [label(t) for t in texts]

json.dump(data, open("data/processed/ner_data.json", "w"))
print(len(data), "docs labeled,", sum(len(d["entities"]) for d in data), "skill mentions")