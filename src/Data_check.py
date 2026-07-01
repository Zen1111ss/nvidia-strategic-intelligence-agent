# check_data.py

import json

with open(r"C:\Users\drsub\Documents\nlp-strategic-intelligence-agent\data\raw\raw_documents.json", "r", encoding="utf-8") as f:
    docs = json.load(f)

print("Total documents:", len(docs))

sources = {}

for doc in docs:
    source = doc["source"]
    sources[source] = sources.get(source, 0) + 1

print("\nSources:")

for k, v in sources.items():
    print(f"{k}: {v}")