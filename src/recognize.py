import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

THRESHOLD = 0.50

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

with open("embeddings.pkl", "rb") as file:
    enrolled_data = pickle.load(file)

image = cv2.imread("data/test/4/Selfie_11.jpeg")

faces = app.get(image)

print("Faces detected:", len(faces))

for face in faces:

    query_embedding = face.embedding
    query_embedding = query_embedding / np.linalg.norm(query_embedding)

    person_scores = {}

    for name, embeddings in enrolled_data.items():

        scores = []

        for stored_embedding in embeddings:

            stored_embedding = stored_embedding / np.linalg.norm(stored_embedding)

            score = np.dot(query_embedding, stored_embedding)

            scores.append(score)

        person_scores[name] = max(scores)

    best_name = max(person_scores, key=person_scores.get)
    best_score = person_scores[best_name]

    print("\nBest match:", best_name)
    print("Similarity:", round(float(best_score), 4))
    print("Threshold:", THRESHOLD)

    if best_score >= THRESHOLD:
        print("Result:", best_name)
    else:
        print("Result: UNKNOWN")