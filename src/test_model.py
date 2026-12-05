import spacy
nlp = spacy.load("C:/resume_models/model-best")
text = "built apis with fastify and rabbitmq, deployed on aws using github actions, strong in python and sql"
print([(e.text, e.label_) for e in nlp(text).ents])