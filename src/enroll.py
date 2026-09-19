import cv2
import os
import pickle
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

enrolled_data = {}

base_path = "data/enrolled"

for person_name in os.listdir(base_path):

    person_path = os.path.join(base_path, person_name)

    if not os.path.isdir(person_path):
        continue

    embeddings = []

    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            print("Could not read:", image_path)
            continue

        faces = app.get(image)

        if len(faces) == 0:
            print("No face detected:", image_path)
            continue

        if len(faces) > 1:
            print("Multiple faces detected:", image_path)
            continue

        embedding = faces[0].embedding

        embeddings.append(embedding)

        print("Enrolled:", person_name, "-", image_name)

    if embeddings:
        enrolled_data[person_name] = embeddings

with open("embeddings.pkl", "wb") as file:
    pickle.dump(enrolled_data, file)

print("\nEnrollment completed.")
print("People enrolled:", list(enrolled_data.keys()))