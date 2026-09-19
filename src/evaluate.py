import cv2
import pickle
import numpy as np
import os
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

with open("embeddings.pkl", "rb") as file:
    enrolled_data = pickle.load(file)

test_folder = "data/test"

for person_name in os.listdir(test_folder):

    person_folder = os.path.join(test_folder, person_name)

    if not os.path.isdir(person_folder):
        continue

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        faces = app.get(image)

        if len(faces) != 1:
            print(image_name, "-> skipped")
            continue

        query_embedding = faces[0].embedding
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

        print(
            "Actual:", person_name,
            "| Image:", image_name,
            "| Predicted:", best_name,
            "| Similarity:", round(float(best_score), 4)
        )