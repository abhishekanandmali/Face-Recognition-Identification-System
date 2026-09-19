# Face Recognition Identification System

A face recognition system that enrolls individuals using facial embeddings
and identifies new faces by comparing their embeddings with the enrolled
database.

## Overview

The system uses a pretrained InsightFace model for face detection and
feature extraction. Each enrolled face is converted into a 512-dimensional
embedding and stored in an enrollment database.

When a new image is provided, the system:

1. Detects the face.
2. Extracts its facial embedding.
3. Compares the embedding with enrolled embeddings.
4. Calculates cosine similarity.
5. Finds the highest similarity score.
6. Applies a similarity threshold.
7. Identifies the person or rejects the face as unknown.

## Features

- Face detection
- Face embedding generation
- Person enrollment
- Multiple images per person
- Cosine similarity matching
- Unknown-person rejection
- Similarity threshold
- Basic evaluation
- Genuine and impostor similarity analysis

## Technologies

- Python
- OpenCV
- InsightFace
- NumPy
- scikit-learn
- ONNX Runtime
- Pickle

## Model

The project uses the pretrained InsightFace `buffalo_l` model.

The model is used for face detection and facial feature extraction.

Each detected face is represented as a 512-dimensional embedding vector.

The project does not train a face recognition model from scratch.

## System Architecture

Input Image
    |
    v
Face Detection
    |
    v
Face Embedding
    |
    v
512-Dimensional Embedding
    |
    v
Cosine Similarity
    |
    v
Best Matching Person
    |
    v
Similarity Threshold
    |
    +----------------------+
    |                      |
    v                      v
IDENTIFIED              UNKNOWN

## Enrollment

The enrollment dataset contains 9 individuals.

Each individual has 12 images used for enrollment.

The directory structure is:

data/enrolled/
    1/
    2/
    3/
    ...
    9/

The enrollment script extracts embeddings from the images and stores them
in `embeddings.pkl`.

## Recognition

A new face is converted into a 512-dimensional embedding.

The embedding is compared against the stored embeddings using cosine
similarity.

For each enrolled person, the highest similarity among their stored
embeddings is used as that person's score.

The person with the highest score becomes the candidate match.

## Unknown Rejection

The system does not automatically accept the highest similarity match.

A similarity threshold of 0.50 is applied.

Decision rule:

- Similarity >= 0.50: Identified
- Similarity < 0.50: Unknown

The threshold was selected using the validation results from genuine and
impostor comparisons.

## Threshold Selection

The validation dataset produced the following results.

### Genuine Comparisons

Lowest genuine similarity: 0.6293
Highest genuine similarity: 0.9542

### Impostor Comparisons

Lowest impostor similarity: -0.0484
Highest impostor similarity: 0.2103
Average impostor similarity: 0.0601

The genuine and impostor scores showed a clear separation on the current
validation dataset. A threshold of 0.50 was selected between these score
ranges.

## Evaluation

### Known-Person Identification

Number of enrolled people: 9

Known test images: 27

Correctly identified: 27

Incorrectly identified: 0

Identification accuracy: 100%

### Impostor Evaluation

Total impostor comparisons: 216

Highest impostor similarity: 0.2103

Average impostor similarity: 0.0601

Lowest impostor similarity: -0.0484

## Dataset Split

For each of the 9 individuals:

- 12 images were used for enrollment.
- 3 images were used for testing.

This resulted in:

- 108 enrollment images
- 27 known test images

## Failure Cases

The system may experience reduced performance in the following situations:

- Poor lighting
- Blurred images
- Large head rotations
- Very small faces
- Partial face occlusion
- Low-quality camera images
- Extreme facial expressions
- Multiple faces in an image
- Images that differ significantly from enrollment conditions

## Limitations

The current evaluation uses a relatively small dataset.

The threshold was selected using the current validation data and may need
to be recalibrated for a different dataset or deployment environment.

The system does not currently include liveness detection.

## Future Improvements

- Increase the number of enrollment images.
- Include more variation in lighting and pose.
- Add face-quality checking.
- Add real-time webcam recognition.
- Add liveness detection.
- Use FAISS or a vector database for larger datasets.
- Add a web-based user interface.
- Improve multiple-face handling.
- Evaluate using a larger independent dataset.

## Project Structure

Face_Recognition_Identification_System/
|
├── data/
│   ├── enrolled/
│   │   ├── 1/
│   │   ├── 2/
│   │   ├── ...
│   │   └── 9/
│   │
│   └── test/
│       ├── 1/
│       ├── 2/
│       ├── ...
│       └── 9/
|
├── src/
│   ├── detect.py
│   ├── embedding_test.py
│   ├── enroll.py
│   ├── check_database.py
│   ├── recognize.py
│   └── evaluate_impostor.py
|
├── results/
│   └── evaluation.txt
|
├── models/
├── embeddings.pkl
├── app.py
├── requirements.txt
└── README.md

## Installation

Create the required Python environment and install the dependencies:

```bash
pip install opencv-python numpy scikit-learn insightface onnxruntime