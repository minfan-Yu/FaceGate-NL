# FaceGate

A real-time face recognition access control system using FaceNet + MTCNN, backed by MongoDB, with a natural language query interface for access logs.

![Demo](123.jpg)

## How It Works

### FaceNet — Face Recognition

[FaceNet](https://arxiv.org/abs/1503.03832) is a deep learning model that maps a face image into a compact 512-dimensional embedding vector, such that faces of the same person cluster close together in vector space.

This project uses `keras-facenet` which bundles:
- **MTCNN** — detects and crops face regions from a camera frame
- **FaceNet** — converts the cropped face into a 512-dim embedding

At registration time, each employee's face photo is encoded into an embedding and saved to MongoDB. At recognition time, the live frame is encoded the same way and compared against all stored embeddings using **cosine similarity**. If the score exceeds the threshold, the person is identified.

```
Camera Frame → MTCNN (detect) → FaceNet (embed) → Cosine Similarity → Identity
```

---

### NL2Query — Natural Language Access Log Queries

After access logs accumulate in MongoDB, you can query them in plain language:
- *"Did Rice show up in January?"*
- *"Which days did Rice appear?"*
- *"How long was Rice here yesterday?"*

Two approaches are benchmarked:

| Method | How it works |
|--------|-------------|
| **NL2Query (Method A)** | LLM parses the question into structured query params (name, time range) → MongoDB fetches only matching records → LLM summarizes the result |
| **Brute Force (Method B)** | Entire access log is stuffed into the LLM prompt and the model reads everything to answer |

NL2Query consistently wins — it retrieves only relevant records, uses far fewer tokens, and answers ~1.1–1.4x faster. The benchmark runs 3 questions automatically and reports the speedup per question.

---

## Features

- **Employee Registration** — Add face images to `employee_faces/`, auto-generate embeddings and store in MongoDB
- **Real-time Recognition** — RTSP camera stream with per-second face detection and identification
- **Access Logging** — Every recognition event is timestamped and saved to MongoDB
- **NL2Query Interface** — Ask natural language questions about who was seen and when
- **NL2Query vs Brute Force Benchmark** — Side-by-side speed and token cost comparison

## Tech Stack

| Component | Library |
|-----------|---------|
| Face Detection | MTCNN (via `keras-facenet`) |
| Face Embedding | FaceNet (512-dim vectors) |
| Similarity | Cosine Similarity |
| Database | MongoDB (local) |
| NL2Query | LLM intent parsing → MongoDB query |
| Camera | OpenCV + RTSP stream |

## Project Structure

```
FaceGate/
├── facenet.ipynb        # Main notebook (registration + recognition + NL2Query)
├── employee_faces/      # Place employee face images here (name_id.png)
└── 123.jpg              # Sample RTSP camera screenshot with detection box
```

## Getting Started

### 1. Install dependencies

```bash
pip install keras-facenet tensorflow pymongo opencv-python
```

### 2. Add employee face images

Place face images in `employee_faces/` using the naming format `name_id.png`:

```
employee_faces/
├── Alice_1.png
├── Bob_2.png
└── Charlie_3.png
```

### 3. Start MongoDB

```bash
mongod
```

### 4. Run the notebook

Open `facenet.ipynb` in Jupyter and run cells in order:

1. **Cell 1** — Install packages
2. **Cell 2** — Register employees (reads `employee_faces/`, stores embeddings in MongoDB)
3. **Cell 3** — Load employee DB from MongoDB into memory
4. **Cell 4** — Start RTSP live monitoring (update the `url` variable to your camera)
5. **Cell 5+** — NL2Query vs Brute Force benchmark

### 5. Configure your RTSP camera

In the monitoring cell, update:

```python
url = "rtsp://admin:password@<camera_ip>:<port>/<stream_id>"
```

## Recognition Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `RECOGNITION_THRESHOLD` | `0.5` | Cosine similarity cutoff for a match |
| `PROCESS_INTERVAL` | `1.0s` | How often FaceNet runs per second |

## MongoDB Collections

- `ai_system.employee` — Employee IDs, names, and face embeddings
- `ai_system.Access_control_system` — Access logs with timestamp, name, confidence, and camera ID

## Requirements

- Python 3.10+
- MongoDB running on `localhost:27017`
- RTSP-compatible IP camera (or test with a local video file)
