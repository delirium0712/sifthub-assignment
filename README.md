# Embedding Model Evaluation for RAG System

A comprehensive evaluation framework to compare embedding models for retrieval-augmented generation (RAG) systems. This project evaluates 5 state-of-the-art embedding models on the Acme Enterprise Platform documentation.

## 📋 Overview

This evaluation framework:
- Tests **5 embedding models** (E5-Large, GTE-Large, BGE-Large, BGE-Base, MiniLM)
- Evaluates on **100 diverse questions** with ground truth relevance judgments
- Measures **6 industry-standard metrics** (NDCG, Recall, Precision, MRR, MAP, Latency)
- Generates comprehensive reports with visualizations

## 🏆 Key Findings

**Winner: E5-Large (intfloat/e5-large-v2)**
- NDCG@5: **0.4136** (highest)
- Latency: **23.32ms** (fastest)
- Best overall balance of accuracy and speed

See `DELIVERABLES.md` for complete results.

## 📁 Project Structure

```
.
├── data/
│   ├── chunks.json                    # Document chunks (46 chunks)
│   └── ground_truth_dataset.json      # 100 questions with relevance scores
├── src/
│   ├── embedding_indexer.py          # Build FAISS indexes
│   ├── retrieval_evaluator.py        # Calculate retrieval metrics
│   └── report_generator.py           # Generate reports & charts
├── indexes/                           # FAISS indexes (generated)
│   ├── e5_large/
│   ├── gte_large/
│   ├── bge_large/
│   ├── bge_base/
│   └── minilm/
├── outputs/                           # Evaluation results (generated)
│   ├── evaluation_report.md          # Main report
│   ├── per_question_analysis.csv     # Detailed results (500 rows)
│   └── *.png                         # 4 visualization charts
├── run_evaluation.py                 # Main pipeline runner
├── requirements.txt                  # Python dependencies
├── DELIVERABLES.md                   # Complete deliverables document
└── README.md                         # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- 8GB+ RAM (for loading embedding models)
- 5GB disk space (for model caches)

### Installation

```bash
# Clone or download this repository
cd sifthub-assignment

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Evaluation

```bash
# Execute complete evaluation pipeline
python run_evaluation.py
```

This will:
1. Build FAISS indexes for 5 embedding models (~5 minutes)
2. Evaluate retrieval on 100 questions (~3 minutes)
3. Generate comprehensive report with charts (~1 minute)

**Total time:** ~10 minutes

### View Results

```bash
# View main report
cat outputs/evaluation_report.md

# View detailed per-question results
head outputs/per_question_analysis.csv

# View visualizations
open outputs/*.png  # macOS
# or
xdg-open outputs/*.png  # Linux
```

## 📊 Evaluation Metrics

- **NDCG@K**: Measures ranking quality (higher is better)
- **Recall@K**: Proportion of relevant documents retrieved
- **Precision@K**: Proportion of retrieved documents that are relevant
- **MRR**: Mean Reciprocal Rank of first relevant document
- **MAP@K**: Mean Average Precision across all queries
- **Latency**: Query execution time in milliseconds

## 🎯 Ground Truth Dataset

The evaluation uses 100 manually annotated questions:
- **79 factual questions**: Direct information retrieval
- **5 summary questions**: High-level overviews
- **16 reasoning questions**: Multi-hop inference

Each question has TREC-style graded relevance (0-3 scale):
- 0: Not relevant
- 1: Marginally relevant
- 2: Relevant
- 3: Highly relevant

## 🔬 Models Evaluated

| Model | Dimensions | Parameters | Provider |
|-------|------------|------------|----------|
| E5-Large | 1024 | 335M | Microsoft |
| GTE-Large | 1024 | 335M | Alibaba |
| BGE-Large | 1024 | 335M | BAAI |
| BGE-Base | 768 | 100M | BAAI |
| MiniLM | 384 | 22M | Microsoft |

## 📈 Results Summary

| Model | NDCG@5 | Recall@5 | Precision@5 | Latency (ms) |
|-------|--------|----------|-------------|--------------|
| E5-Large | **0.4136** | 0.5733 | **0.1260** | **23.32** |
| GTE-Large | 0.3977 | 0.5567 | 0.1220 | 25.16 |
| BGE-Large | 0.3931 | 0.5417 | 0.1200 | 92.64 |
| BGE-Base | 0.3837 | **0.5733** | 0.1240 | 46.93 |
| MiniLM | 0.3794 | 0.5617 | 0.1240 | 42.84 |

## 📝 Deliverables

All deliverables are complete and ready for review:

1. ✅ **Ground Truth Dataset** - `data/ground_truth_dataset.json`
2. ✅ **Evaluation Criteria** - Documented in report
3. ✅ **Model Selection** - 5 models (exceeded requirement of 3)
4. ✅ **Evaluation Results** - `outputs/per_question_analysis.csv`
5. ✅ **Conclusion** - `outputs/evaluation_report.md`
6. ✅ **Codebase** - Clean, documented code in `src/`

See `DELIVERABLES.md` for detailed documentation.

## 🛠️ Technical Details

### Chunking Strategy
- **Chunk Size**: 1400 characters
- **Overlap**: 150 characters
- **Method**: Recursive character splitting
- **Total Chunks**: 46

### Indexing
- **Vector Database**: FAISS (IndexFlatIP)
- **Similarity Metric**: Inner product (cosine similarity for normalized vectors)
- **Normalization**: Model-specific (see configuration)

### Retrieval
- **Top-K**: 10 documents retrieved per query
- **Metrics Calculated**: @3, @5, and @10 for most metrics
- **Evaluation**: Per-question and aggregated results

## 🔧 Code Architecture

### `embedding_indexer.py`
- Loads embedding models using sentence-transformers
- Generates embeddings for all document chunks
- Builds FAISS indexes for fast similarity search
- Saves indexes and chunk ID mappings

### `retrieval_evaluator.py`
- Loads ground truth questions and relevance judgments
- Retrieves top-K documents for each question
- Calculates NDCG, Recall, Precision, MRR, MAP metrics
- Generates per-question detailed results

### `report_generator.py`
- Aggregates results across all models
- Generates comprehensive markdown report
- Creates 4 visualization charts (matplotlib/seaborn)
- Exports CSV for further analysis

### `run_evaluation.py`
- Orchestrates end-to-end pipeline
- Validates input files
- Executes steps sequentially
- Handles errors gracefully

## 📦 Dependencies

Key libraries:
- `sentence-transformers` - Embedding models
- `faiss-cpu` - Vector similarity search
- `pandas` - Data analysis
- `matplotlib` & `seaborn` - Visualizations
- `numpy` - Numerical operations

See `requirements.txt` for complete list.

## 🤝 Contributing

This is a completed evaluation project. For questions or issues:
1. Review `DELIVERABLES.md` for detailed documentation
2. Check `outputs/evaluation_report.md` for results
3. Examine code comments for implementation details

## 📄 License

This project is submitted as part of an academic/institutional evaluation.

## 🙏 Acknowledgments

- Embedding models from HuggingFace Model Hub
- FAISS library from Facebook Research
- Evaluation methodology based on TREC standards

---

**Project Status**: ✅ Complete - Ready for Submission

**Last Updated**: October 20, 2025

**Evaluation Time**: ~10 minutes for complete pipeline

**Key Result**: E5-Large recommended for production deployment
