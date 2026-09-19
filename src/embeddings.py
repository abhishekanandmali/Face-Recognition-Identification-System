import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

image = cv2.imread("data/enrolled/Abhishek/test3.jpeg")

faces = app.get(image)

print("Number of faces:", len(faces))

if len(faces) > 0:
    embedding = faces[0].embedding

    print("Embedding type:", type(embedding))
    print("Embedding shape:", embedding.shape)
    print("First 10 values:", embedding[:10])