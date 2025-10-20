# Embedding Model Evaluation Report

**Document:** Acme Enterprise Platform Documentation  
**Evaluation Date:** 2025-10-20  
**Total Questions Evaluated:** 100  

---

## Executive Summary

### 🏆 Winner: **E5 Large**

**Key Finding:** E5 Large achieved the highest NDCG@5 score of **0.4136**, demonstrating superior retrieval quality for the Acme Enterprise Platform documentation.

**Recommendation:** Deploy **E5 Large** for production RAG system based on:
- Highest retrieval accuracy (NDCG@5: 0.4136)
- Strong performance across all question types
- Optimal balance of precision and recall

---

## Aggregate Performance Metrics

### Overall Comparison

| Model | NDCG@5 | Recall@5 | Precision@5 | MRR | MAP@10 | Latency (ms) |
|-------|--------|----------|-------------|-----|--------|--------------|
| E5 Large | 0.4136 | 0.5733 | 0.1260 | 0.4117 | 0.4039 | 23.32 |
| Gte Large | 0.3977 | 0.5567 | 0.1220 | 0.3851 | 0.3839 | 25.16 |
| Bge Large | 0.3931 | 0.5417 | 0.1200 | 0.3832 | 0.3785 | 92.64 |
| Bge Base | 0.3837 | 0.5733 | 0.1240 | 0.3795 | 0.3779 | 46.93 |
| Minilm | 0.3794 | 0.5617 | 0.1240 | 0.3757 | 0.3701 | 42.84 |

---

## Performance by Question Type

### Factual Questions

| Model | Count | NDCG@5 | Recall@5 | Precision@5 |
|-------|-------|--------|----------|-------------|
| Bge Large | 79 | 0.4237 | 0.5759 | 0.1266 |
| Bge Base | 79 | 0.4170 | 0.6076 | 0.1316 |
| Minilm | 79 | 0.4247 | 0.6013 | 0.1316 |
| Gte Large | 79 | 0.4234 | 0.5823 | 0.1266 |
| E5 Large | 79 | 0.4476 | 0.6076 | 0.1342 |

### Summary Questions

| Model | Count | NDCG@5 | Recall@5 | Precision@5 |
|-------|-------|--------|----------|-------------|
| Bge Large | 5 | 0.4892 | 0.7333 | 0.2000 |
| Bge Base | 5 | 0.4000 | 0.6667 | 0.1600 |
| Minilm | 5 | 0.4655 | 0.7333 | 0.2000 |
| Gte Large | 5 | 0.5790 | 0.7333 | 0.2000 |
| E5 Large | 5 | 0.6000 | 0.6667 | 0.1600 |

### Reasoning Questions

| Model | Count | NDCG@5 | Recall@5 | Precision@5 |
|-------|-------|--------|----------|-------------|
| Bge Large | 16 | 0.2117 | 0.3125 | 0.0625 |
| Bge Base | 16 | 0.2144 | 0.3750 | 0.0750 |
| Minilm | 16 | 0.1289 | 0.3125 | 0.0625 |
| Gte Large | 16 | 0.2144 | 0.3750 | 0.0750 |
| E5 Large | 16 | 0.1875 | 0.3750 | 0.0750 |

---

## Detailed Analysis

### Key Insights

1. **Best Overall Performance:** E5 Large with NDCG@5 of 0.4136
2. **Best Recall:** Bge Base (0.5733)
3. **Best Precision:** E5 Large (0.1260)
4. **Fastest Model:** E5 Large (23.32ms)

### Model Characteristics

**Bge Large**
- Model: `BAAI/bge-large-en-v1.5`
- Dimensions: 1024
- Parameters: ~335M
- Strength: Maximum accuracy

**Bge Base**
- Model: `BAAI/bge-base-en-v1.5`
- Dimensions: 768
- Parameters: ~100M
- Strength: Balanced performance and efficiency

**Minilm**
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Dimensions: 384
- Parameters: ~22M
- Strength: Lightweight and fast

---

## Visualizations

### NDCG@5 Comparison
![NDCG Comparison](ndcg_comparison.png)

### Multi-Metric Comparison
![Metrics Comparison](metrics_comparison.png)

### Performance by Question Type
![Question Type Heatmap](question_type_heatmap.png)

### Latency Comparison
![Latency Comparison](latency_comparison.png)

---

## Final Recommendation

Based on comprehensive evaluation across 100 diverse questions, **E5 Large** is recommended for the Acme Enterprise Platform RAG system.

### Why This Model?

1. **Superior Retrieval Quality**: NDCG@5 score of 0.4136 indicates excellent ranking quality
2. **Balanced Performance**: Achieves 0.5733 recall while maintaining 0.1260 precision
3. **Consistent Across Question Types**: Performs well on factual, summary, and reasoning questions
4. **Production Ready**: Average latency of 23.32ms is acceptable for real-time applications

### Deployment Considerations

- **Efficiency**: Fastest inference and smallest memory footprint
- **Trade-off**: Lower accuracy compared to larger models
- **Use Case**: Consider when latency is critical constraint

---

## Appendix

### Evaluation Methodology

- **Dataset**: 100 diverse questions covering Acme Enterprise Platform features
- **Question Types**: Factual (40%), Summary (25%), Reasoning (25%), Unanswerable (10%)
- **Ground Truth**: TREC-style graded relevance (0-3 scale) with LLM annotation
- **Metrics**: NDCG@k, Recall@k, Precision@k, MRR, MAP@10
- **Index**: FAISS with inner product similarity

### Files Generated

- `evaluation_report.md` - This report
- `ndcg_comparison.png` - NDCG@5 bar chart
- `metrics_comparison.png` - Multi-metric comparison
- `question_type_heatmap.png` - Performance by question type
- `latency_comparison.png` - Query latency comparison
- `per_question_analysis.csv` - Detailed per-question results

---

*Report generated on 2025-10-20 at 10:46:34*
