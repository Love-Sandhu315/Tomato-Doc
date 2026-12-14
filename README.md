# 🍅 TomatoDoc

**Tomato Disease Detection & Advisory System**

*From leaf images to context-grounded agricultural guidance — combining computer vision, retrieval-augmented generation and local LLM inference.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNetV2--S-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white) ![FAISS](https://img.shields.io/badge/Retrieval-FAISS-0467DF) ![Ollama](https://img.shields.io/badge/LLM-Ollama-black) ![Status](https://img.shields.io/badge/Status-Research%20prototype-green)

| 98.33% | 10 | 384 | Local |
|:---:|:---:|:---:|:---:|
| Reported test accuracy | Leaf classes | Embedding dimensions | LLM inference |

[Overview](#overview) · [Architecture](#system-architecture) · [Results](#experimental-results) · [Installation](#installation) · [Roadmap](#research-roadmap)

*TomatoDoc Interface*

<img width="451" height="235" alt="image" src="https://github.com/user-attachments/assets/2bf4a376-b6a2-4d97-b47a-e2ae615a8435" />

## Overview

TomatoDoc is an AI-powered agricultural decision-support prototype that identifies tomato leaf diseases from images and generates contextual guidance using a curated agricultural knowledge base. Rather than stopping at a disease label, it connects an EfficientNetV2-S classifier to a retrieval-augmented generation (RAG) pipeline running locally through Ollama.

Developed by Lovepreet Singh as a B.Tech Computer Science and Engineering final-year project at Guru Nanak Dev University, Amritsar (2023–2026).

## Key features

- Image-based classification of nine disease/pest categories and healthy leaves.
- Prediction confidence visualization and image preview.
- Semantic retrieval with FAISS and Maximal Marginal Relevance (MMR).
- Structured advisory covering overview, symptoms, causes, treatment, prevention and severity, with source references.
- Local Phi-3 Mini inference without a paid cloud LLM API, after required models are downloaded.
- Interactive Streamlit interface and downloadable advisory reports.

## System architecture

```mermaid
flowchart TD
    A[Tomato leaf image] --> B[Streamlit interface]
    B --> C[RGB conversion, resize and normalization]
    C --> D[EfficientNetV2-S classifier]
    D --> E[Disease label and confidence]
    E --> F[Disease-related query]
    F --> G[MiniLM query embedding]
    G --> H[FAISS / MMR retrieval]
    K[Agricultural knowledge JSON] --> L[Chunking and embeddings]
    L --> H
    H --> I[Retrieved context and structured prompt]
    I --> J[Phi-3 Mini via Ollama]
    J --> M[Advisory and source references]
    E --> N[Results dashboard]
    M --> N
```

## Dataset

The classifier uses the tomato subset of PlantVillage. The project report lists 18,160 images across ten classes. These are dataset-level counts, not a verified post-deduplication split manifest.

| Class | Images |
|---|---:|
| Bacterial Spot | 2,127 |
| Early Blight | 1,000 |
| Late Blight | 1,909 |
| Leaf Mold | 952 |
| Septoria Leaf Spot | 1,771 |
| Spider Mites | 1,676 |
| Target Spot | 1,404 |
| Yellow Leaf Curl Virus | 5,357 |
| Tomato Mosaic Virus | 373 |
| Healthy | 1,591 |
| **Total** | **18,160** |

Training preprocessing includes 224 × 224 random resized crops, horizontal/vertical flips, rotation up to 30°, color jitter, affine shear, grayscale conversion, random erasing and ImageNet normalization.

## Model architecture and training

ImageNet-pretrained EfficientNetV2-S with a custom ten-class classification head:

```text
1280 features → Dropout(0.4) → Linear(1280, 512)
              → SiLU → Dropout(0.3) → Linear(512, 10)
```

| Configuration | Value |
|---|---|
| Phase 1 | Frozen backbone, epochs 1–10 |
| Phase 2 | Fine-tune last four feature blocks, up to epoch 40 |
| Learning rates | 1e-3 / 3e-5 |
| Optimizer | AdamW, weight decay 1e-4 |
| Loss | Cross-entropy, label smoothing 0.1 |
| Scheduler | Cosine annealing with warm restarts |
| Batch size | 32 |
| Gradient clipping | Max norm 1.0 |
| Early stopping | Patience 12, validation accuracy |

## Retrieval-augmented generation

The knowledge base described in the report combines 13 URLs from University of Minnesota Extension and UC IPM with five supplementary hand-authored documents. BeautifulSoup is used for text extraction.

| Component | Configuration |
|---|---|
| Text splitting | RecursiveCharacterTextSplitter |
| Chunk size / overlap | 800 / 120 characters |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimensions | 384 |
| Index | FAISS flat L2 |
| Retrieval | MMR, 15 candidates → 5 chunks |
| Generation | LangChain RetrievalQA (`stuff`) |
| Local model | Phi-3 Mini via Ollama |

Retrieved text is combined with a disease-related query and a structured prompt. Retrieval provides supporting context but does not guarantee factual correctness or safe treatment recommendations.

## Experimental results

The following are preliminary figures reported in Chapter 6 of the project report, not independently reproduced benchmarks.

| Metric | Reported value |
|---|---:|
| Test accuracy | 98.33% |
| Best validation accuracy | 98.11% |
| Macro F1-score | 0.9873 |
| Weighted F1-score | 0.9833 |
| Test set size | 2,724 |
| Training epochs | 34 (early stopping) |

The report describes confusion between visually similar classes, including Early Blight and Target Spot. The figures above require reconciliation with the original evaluation logs: the report conclusion gives a different accuracy (98.37%), and its per-class supports do not sum to the stated test size. External field-image performance and quantitative RAG reliability remain to be established. No claim of clinical/agronomic validation or state-of-the-art performance is made.

## Application screenshots

**Disease prediction and confidence visualization**

<img width="451" height="239" alt="image" src="https://github.com/user-attachments/assets/ac4c82e0-12e9-49e2-96ef-9796867d5a9e" />



**Generated agricultural advisory**

<img width="451" height="235" alt="image" src="https://github.com/user-attachments/assets/c7363661-1cb9-43a3-a8ad-cee6036f1811" />




## Technology stack

| Layer | Tools |
|---|---|
| Computer vision | PyTorch, EfficientNetV2-S, Pillow, NumPy |
| Retrieval | LangChain, FAISS, Sentence Transformers |
| Generation | Ollama, Phi-3 Mini |
| Knowledge ingestion | BeautifulSoup |
| Interface | Streamlit, Plotly |
| Version control | Git, Git LFS |

## Repository structure

```text
Tomato-Doc/
├── app.py                    # Streamlit application
├── cnn_inference.py          # Image classification
├── rag_pipeline.py           # Retrieval and advisory generation
├── build_knowledge_base.py   # Knowledge base preparation
├── raw_disease_docs.json     # Agricultural knowledge corpus
├── model_metadata.json       # Model metadata
├── tomato_best_model.pth     # Model checkpoint (Git LFS)
├── requirements.txt          # Python dependencies
├── .gitattributes            # Git LFS configuration
├── .gitignore
├── assets/                   # Documentation screenshots
└── README.md
```

## Installation

The report describes a Windows 11, Python 3.12 environment with an Intel i5 and 8 GB RAM. Local generation speed depends on available hardware. The following is a proposed setup based on the repository filenames and report; it has not been tested against a fresh clone.

### 1. Clone and download model weights

Install [Git LFS](https://git-lfs.com/) and [Python 3.12](https://www.python.org/downloads/) first.

```powershell
git lfs install
git clone https://github.com/Love-Sandhu315/Tomato-Doc.git
cd Tomato-Doc
git lfs pull
```

### 2. Install Python dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Set up local inference

Install [Ollama](https://ollama.com/) and start it. Download the model:

```powershell
ollama pull phi3:mini
ollama list
```

Confirm that the model tag matches the configuration in `rag_pipeline.py`. Initial dependency and model downloads require internet access.

### 4. Prepare the knowledge index

The generated `tomato_rag_db/` directory is excluded from Git. Review `build_knowledge_base.py` for its inputs and options before running:

```powershell
python build_knowledge_base.py
```

### 5. Launch

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). Upload a clear JPG, PNG or WEBP tomato leaf image, review the predicted class and confidence, and generate the advisory.

## Limitations

- Supports tomato leaves only; unrelated images may receive incorrect predictions.
- Controlled dataset performance does not establish field reliability.
- Classification confidence is not necessarily calibrated probability.
- Advisory quality depends on source coverage and generation behavior; severity text is not a validated image-based severity measurement.
- Verify treatment guidance with a qualified agricultural professional and applicable product labels. This prototype is not a substitute for expert diagnosis.

## Research roadmap

- [ ] Audit exact and near-duplicate images and publish reproducible split manifests.
- [ ] Compare CNN baselines under consistent experimental conditions.
- [ ] Evaluate external field images and out-of-distribution inputs.
- [ ] Validate explainability, confidence calibration and abstention.
- [ ] Evaluate disease-conditioned hybrid retrieval, BM25 and reranking.
- [ ] Benchmark retrieval quality, citation accuracy and advisory faithfulness.
- [ ] Conduct ablation studies and publish reproducible experiment scripts.
- [ ] Prepare a research manuscript.

## References and acknowledgements

- Tan & Le (2021), *EfficientNetV2: Smaller Models and Faster Training* — [paper](https://arxiv.org/abs/2104.00298).
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* — [paper](https://arxiv.org/abs/2005.11401).
- Hughes & Salathé (2015), *An open access repository of images on plant health* — [paper](https://arxiv.org/abs/1511.08060).
- Agricultural knowledge sources: [University of Minnesota Extension](https://extension.umn.edu/) and [UC IPM](https://ipm.ucanr.edu/).
- [FAISS](https://github.com/facebookresearch/faiss), [MiniLM embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [Ollama](https://ollama.com/).

Third-party data, models and agricultural texts retain their respective rights and terms. Verify redistribution permissions for the knowledge corpus and screenshots. No repository-wide license is asserted here.

## Author

**Lovepreet Singh** — AI/ML developer

[GitHub](https://github.com/Love-Sandhu315) · [Portfolio](https://portfolio-2c74a.web.app/)
