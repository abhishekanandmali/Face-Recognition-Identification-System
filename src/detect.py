import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

image = cv2.imread("data/test/oneFace.jpg")

faces = app.get(image)

print("Number of faces detected:", len(faces))

for face in faces:
    print("Bounding box:", face.bbox)

    x1, y1, x2, y2 = face.bbox.astype(int)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

cv2.imshow("Face Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()