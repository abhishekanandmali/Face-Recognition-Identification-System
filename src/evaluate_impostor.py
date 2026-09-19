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

all_impostor_scores = []

for actual_person in os.listdir(test_folder):

    person_folder = os.path.join(test_folder, actual_person)

    if not os.path.isdir(person_folder):
        continue

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        faces = app.get(image)

        if len(faces) != 1:
            continue

        query_embedding = faces[0].embedding
        query_embedding = query_embedding / np.linalg.norm(query_embedding)

        for enrolled_person, embeddings in enrolled_data.items():

            if enrolled_person == actual_person:
                continue

            best_score = -1

            for stored_embedding in embeddings:

                stored_embedding = stored_embedding / np.linalg.norm(stored_embedding)

                score = np.dot(query_embedding, stored_embedding)

                if score > best_score:
                    best_score = score

            all_impostor_scores.append(best_score)

            print(
                "Actual:", actual_person,
                "| Compared with:", enrolled_person,
                "| Image:", image_name,
                "| Similarity:", round(float(best_score), 4)
            )

print("\n==============================")
print("IMPOSTOR SCORE SUMMARY")
print("==============================")

print(
    "Number of impostor comparisons:",
    len(all_impostor_scores)
)

print(
    "Highest impostor similarity:",
    round(float(max(all_impostor_scores)), 4)
)

print(
    "Lowest impostor similarity:",
    round(float(min(all_impostor_scores)), 4)
)

print(
    "Average impostor similarity:",
    round(float(np.mean(all_impostor_scores)), 4)
)