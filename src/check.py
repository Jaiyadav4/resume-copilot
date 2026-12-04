import json, random
data = json.load(open("data/processed/ner_data.json"))
for d in random.sample(data, 30):
    print([d["text"][s:e] for s, e, _ in d["entities"]][:15])