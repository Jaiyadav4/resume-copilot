import json, random, spacy
from spacy.tokens import DocBin

random.seed(42)
data = json.load(open("data/processed/ner_data.json"))
random.shuffle(data)
n = int(len(data) * 0.8)
nlp = spacy.blank("en")

def build(items, path):
    db = DocBin()
    for d in items:
        doc = nlp.make_doc(d["text"])
        ents = []
        for s, e, l in d["entities"]:
            sp = doc.char_span(s, e, label=l, alignment_mode="contract")
            if sp:
                ents.append(sp)
        doc.ents = spacy.util.filter_spans(ents)
        db.add(doc)
    db.to_disk(path)

build(data[:n], "data/processed/train.spacy")
build(data[n:], "data/processed/dev.spacy")
print("train:", n, "dev:", len(data) - n)