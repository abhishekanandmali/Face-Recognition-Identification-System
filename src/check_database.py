import pickle

with open("embeddings.pkl", "rb") as file:
    data = pickle.load(file)

print("People:", list(data.keys()))

for name, embeddings in data.items():
    print(name, "->", len(embeddings), "embeddings")

    for embedding in embeddings:
        print("   Shape:", embedding.shape)