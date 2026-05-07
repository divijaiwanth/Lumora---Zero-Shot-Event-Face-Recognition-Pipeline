# Lumora - Zero-Shot Event Face Recognition Pipeline

**Lumora** is a robust, production-grade, zero-shot face recognition system designed specifically for chaotic, high-density event photography such as weddings, concerts, festivals, and parties.

It processes thousands of raw event photos, accurately detects and aligns faces, generates high-quality embeddings, builds a lightning-fast vector index, and provides an intuitive Streamlit web app where users can upload a selfie and instantly find matching photos with visual verification.

---

## 📊 System Architecture

![Lumora Pipeline](./assets/pipeline-diagram.svg)

---

## ✨ Key Features

- **True Zero-Shot Search** — Works with just one selfie, no training or labeling needed
- **Optimized for Real-World Events** — Handles dense crowds, extreme angles, partial occlusions, and varied lighting
- **High-Precision Pipeline** — RetinaFace detection + Affine alignment + ArcFace embeddings
- **Blazing Fast Retrieval** — FAISS `IndexFlatIP` enables sub-second searches on large galleries
- **Visual Proof** — Automatically draws green bounding boxes around matched faces in original photos
- **Scoped Search** — Filter results by specific events

---

## 🧱 Project Structure

```bash
lumora/
├── data/
│   ├── raw/              # Event-wise raw photo folders
│   ├── processed/        # Aligned 112x112 face crops
│   └── embeddings/       # Generated face embeddings
├── pipeline/
│   ├── detect_align.py
│   ├── embed.py
│   ├── index.py
│   └── search.py
├── app/
│   └── streamlit_app.py
├── assets/               # Documentation images
├── utils/
├── index/
│   ├── faiss.index
│   └── metadata.pkl
├── models/               # InsightFace models (auto-downloaded)
├── requirements.txt
└── README.md
```

---

# 🚀 Quick Start

## 1. Installation

```bash
git clone https://github.com/divijaiwanth/lumora.git
cd lumora
pip install -r requirements.txt
```

---

## 2. Prepare Dataset

You can either:

- Use the **Kaggle - Social Event Face Recognition** dataset
- **OR use your own event photos** (recommended for custom testing)

Place all event-wise photo folders inside:

```bash
data/raw/
```

Example:

```bash
data/raw/
├── wedding/
├── concert/
├── birthday_party/
└── festival/
```

Lumora will automatically process all images inside these folders during the pipeline stages.

Supported use cases include:

- Weddings
- Concerts
- College events
- Festivals
- Parties
- Personal photo collections

---

**Kaggle - Social Event Face Recognition**

Extract the event folders into:

```bash
data/raw/
```

---

## 📦 Required Local Files

Large files such as datasets, embeddings, processed images, and model weights are intentionally excluded from this repository to keep the project lightweight and GitHub-friendly.

After cloning the repository, manually place the required files in the following directories:

```bash
data/raw/           # Raw event photos
data/processed/     # Processed aligned face crops
data/embeddings/    # Generated embeddings
models/             # ArcFace / InsightFace weights
index/              # FAISS indexes and metadata
```

These files are ignored using `.gitignore` and must be generated locally by running the pipeline.

---

## 3. Run the Pipeline

### Step 1 — Face Detection & Alignment

```bash
python pipeline/detect_align.py
```

### Step 2 — Generate ArcFace Embeddings

```bash
python pipeline/embed.py
```

### Step 3 — Build FAISS Index

```bash
python pipeline/index.py
```

---

## 4. Launch the Web App

```bash
streamlit run app/streamlit_app.py
```

---

# 🛠 Technology Stack

| Component | Technology |
|---|---|
| Detection | RetinaFace (InsightFace) |
| Recognition | ArcFace (ResNet-100) |
| Embeddings | 512-dim L2-normalized vectors |
| Vector Database | FAISS (`IndexFlatIP`) |
| Alignment & Processing | OpenCV |
| Frontend | Streamlit |
| Core Language | Python |

---

# 🔍 How It Works

## 1. Detection & Alignment

RetinaFace detects all faces and extracts 5-point landmarks.

- Affine transformation aligns eyes horizontally
- Faces are cropped and resized to **112×112**

---

## 2. Embedding Generation

ArcFace extracts highly discriminative **512-dimensional embeddings** optimized using **Angular Margin Loss**.

---

## 3. Indexing

Embeddings are stored in a FAISS `IndexFlatIP` index for ultra-fast cosine similarity search.

---

## 4. Querying

User uploads a selfie and the same preprocessing pipeline is applied:

- Face detection
- Alignment
- Embedding generation
- Top-K similarity retrieval

Matched photos are returned with **bounding box visualization** for easy verification.

---

# 💡 Why Lumora?

Lumora showcases strong end-to-end Computer Vision engineering skills — from handling messy real-world event data to building a complete, scalable, and user-friendly face search platform.

It combines:

- Face detection and alignment
- Deep metric learning embeddings
- High-speed vector similarity search
- Real-world event photo retrieval
- Interactive deployment with Streamlit

into one complete production-ready pipeline.

---

# ❤️ Made With Passion

Made with ❤️ by **Divi Jaiwanth**