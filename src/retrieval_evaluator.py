#!/usr/bin/env python3
"""
Retrieval Evaluator
Evaluates embedding model retrieval performance using industry-standard metrics.

This module:
- Loads ground truth questions and relevance judgments
- Retrieves top-K documents using each embedding model
- Calculates metrics: NDCG@K, Recall@K, Precision@K, MRR, MAP@K
- Saves detailed per-question results
"""

import json
import sys
import pickle
import time
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import os

# Disable parallelism for stability
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import faiss
from sentence_transformers import SentenceTransformer


# Embedding models configuration (must match indexer)
MODELS = {
    "bge_large": {
        "name": "BAAI/bge-large-en-v1.5",
        "dimensions": 1024,
        "normalize_embeddings": True
    },
    "bge_base": {
        "name": "BAAI/bge-base-en-v1.5",
        "dimensions": 768,
        "normalize_embeddings": True
    },
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dimensions": 384,
        "normalize_embeddings": True
    },
    "gte_large": {
        "name": "thenlper/gte-large",
        "dimensions": 1024,
        "normalize_embeddings": False
    },
    "e5_large": {
        "name": "intfloat/e5-large-v2",
        "dimensions": 1024,
        "normalize_embeddings": True
    }
}


class MetricsCalculator:
    """Calculate various retrieval metrics"""
    
    @staticmethod
    def calculate_ndcg(relevance_scores: List[int], k: int = 5) -> float:
        """
        Calculate NDCG@k
        relevance_scores: list of relevance scores for top-k retrieved docs
        """
        def dcg(scores):
            return np.sum([
                (2**score - 1) / np.log2(idx + 2) 
                for idx, score in enumerate(scores)
            ])
        
        if not relevance_scores or k == 0:
            return 0.0
        
        # Actual DCG
        actual_dcg = dcg(relevance_scores[:k])
        
        # Ideal DCG (sort by relevance)
        ideal_scores = sorted(relevance_scores, reverse=True)
        ideal_dcg = dcg(ideal_scores[:k])
        
        return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0
    
    @staticmethod
    def calculate_recall(retrieved_relevant: List[str], total_relevant: List[str], k: int = 5) -> float:
        """
        Recall@k = (relevant in top-k) / (total relevant)
        """
        if not total_relevant:
            return 0.0
        
        retrieved_set = set(retrieved_relevant[:k])
        total_set = set(total_relevant)
        
        relevant_retrieved = len(retrieved_set & total_set)
        return relevant_retrieved / len(total_set)
    
    @staticmethod
    def calculate_precision(retrieved_relevant: List[str], k: int = 5) -> float:
        """
        Precision@k = (relevant in top-k) / k
        """
        if k == 0:
            return 0.0
        
        return len(retrieved_relevant[:k]) / k
    
    @staticmethod
    def calculate_mrr(first_relevant_rank: int) -> float:
        """
        MRR = 1 / rank of first relevant document (1-indexed)
        """
        return 1.0 / first_relevant_rank if first_relevant_rank > 0 else 0.0
    
    @staticmethod
    def calculate_map(relevance_scores: List[int], k: int = 10) -> float:
        """
        Mean Average Precision@k
        """
        precisions = []
        num_relevant = 0
        
        for i, score in enumerate(relevance_scores[:k]):
            if score >= 1:  # Consider relevant
                num_relevant += 1
                precision_at_i = num_relevant / (i + 1)
                precisions.append(precision_at_i)
        
        return np.mean(precisions) if precisions else 0.0
    
    @staticmethod
    def calculate_hit_rate(retrieved_relevant: List[str], k: int = 5) -> float:
        """
        Hit Rate@k = 1 if at least one relevant in top-k, else 0
        """
        return 1.0 if len(retrieved_relevant[:k]) > 0 else 0.0


class RetrievalEvaluator:
    """Evaluate retrieval performance for embedding models"""
    
    def __init__(self, indexes_dir: Path, chunks: List[Dict]):
        self.indexes_dir = indexes_dir
        self.chunks = chunks
        self.chunk_id_to_idx = {chunk['chunk_id']: idx for idx, chunk in enumerate(chunks)}
        self.models = {}
        self.indexes = {}
        self.chunk_mappings = {}
        self.metrics_calc = MetricsCalculator()
    
    def load_model_index(self, model_key: str, model_config: Dict):
        """Load model, index, and chunk mapping"""
        print(f"  Loading {model_key}...")
        
        model_dir = self.indexes_dir / model_key
        
        # Load model
        model = SentenceTransformer(model_config['name'])
        self.models[model_key] = model
        
        # Load FAISS index
        index_path = model_dir / "faiss_index.bin"
        index = faiss.read_index(str(index_path))
        self.indexes[model_key] = index
        
        # Load chunk mapping
        mapping_path = model_dir / "chunk_mapping.pkl"
        with open(mapping_path, 'rb') as f:
            chunk_mapping = pickle.load(f)
        self.chunk_mappings[model_key] = chunk_mapping
        
        print(f"    ✅ Loaded: {index.ntotal} vectors")
    
    def retrieve_top_k(
        self, 
        question: str, 
        model_key: str, 
        k: int = 10
    ) -> Tuple[List[str], List[float], float]:
        """
        Retrieve top-k chunks for a question
        Returns: (chunk_ids, scores, latency)
        """
        model = self.models[model_key]
        index = self.indexes[model_key]
        chunk_mapping = self.chunk_mappings[model_key]
        model_config = MODELS[model_key]
        
        # Prepare query
        query_text = question
        if model_config.get('query_instruction'):
            query_text = f"{model_config['query_instruction']} {question}"
        
        # Encode query (safe mode)
        start_time = time.time()
        query_embedding = model.encode(
            [query_text],
            normalize_embeddings=model_config['normalize_embeddings'],
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=1
        )
        
        # Search index
        scores, indices = index.search(query_embedding.astype('float32'), k)
        latency = time.time() - start_time
        
        # Map indices to chunk IDs
        retrieved_chunk_ids = [chunk_mapping[idx] for idx in indices[0]]
        retrieved_scores = scores[0].tolist()
        
        return retrieved_chunk_ids, retrieved_scores, latency
    
    def evaluate_question(self, question: Dict, model_key: str) -> Dict:
        """Evaluate retrieval for one question"""
        ground_truth = question.get('ground_truth', [])
        if not ground_truth:
            return {'question_id': question['question_id'], 'model': model_key, 'skipped': True}
        
        retrieved_ids, scores, latency = self.retrieve_top_k(question['question'], model_key, k=10)
        
        gt_mapping = {gt['chunk_id']: gt['relevance_score'] for gt in ground_truth}
        gt_chunk_ids = [gt['chunk_id'] for gt in ground_truth if gt['relevance_score'] >= 1]
        relevance_scores = [gt_mapping.get(cid, 0) for cid in retrieved_ids]
        
        first_relevant_rank = 0
        for rank, cid in enumerate(retrieved_ids, 1):
            if cid in gt_chunk_ids:
                first_relevant_rank = rank
                break
        
        relevant_retrieved = [cid for cid in retrieved_ids if cid in gt_chunk_ids]
        
        return {
            'question_id': question['question_id'],
            'question_type': question.get('question_type', 'unknown'),
            'model': model_key,
            'skipped': False,
            'ndcg@3': self.metrics_calc.calculate_ndcg(relevance_scores, k=3),
            'ndcg@5': self.metrics_calc.calculate_ndcg(relevance_scores, k=5),
            'ndcg@10': self.metrics_calc.calculate_ndcg(relevance_scores, k=10),
            'recall@3': self.metrics_calc.calculate_recall(relevant_retrieved, gt_chunk_ids, k=3),
            'recall@5': self.metrics_calc.calculate_recall(relevant_retrieved, gt_chunk_ids, k=5),
            'recall@10': self.metrics_calc.calculate_recall(relevant_retrieved, gt_chunk_ids, k=10),
            'precision@3': self.metrics_calc.calculate_precision(relevant_retrieved, k=3),
            'precision@5': self.metrics_calc.calculate_precision(relevant_retrieved, k=5),
            'precision@10': self.metrics_calc.calculate_precision(relevant_retrieved, k=10),
            'mrr': self.metrics_calc.calculate_mrr(first_relevant_rank),
            'map@10': self.metrics_calc.calculate_map(relevance_scores, k=10),
            'hit_rate@5': self.metrics_calc.calculate_hit_rate(relevant_retrieved, k=5),
            'latency_ms': latency * 1000,
            'total_ground_truth': len(gt_chunk_ids),
            'retrieved_relevant_count': len(relevant_retrieved)
        }
    
    def evaluate_model(self, questions: List[Dict], model_key: str) -> Dict:
        """
        Evaluate one model on all questions
        """
        print(f"\n{'='*60}")
        print(f"🎯 Evaluating: {model_key}")
        print(f"{'='*60}")
        
        results = []
        
        for i, question in enumerate(questions):
            if i % 20 == 0:
                print(f"  Progress: {i}/{len(questions)}", flush=True)
            result = self.evaluate_question(question, model_key)
            results.append(result)
        
        # Aggregate metrics (skip unanswerable questions)
        valid_results = [r for r in results if not r.get('skipped', False)]
        
        if not valid_results:
            print(f"⚠️  No valid results for {model_key}")
            return {'model': model_key, 'error': 'no_valid_results'}
        
        # Calculate averages
        aggregate = {
            'model': model_key,
            'model_name': MODELS[model_key]['name'],
            'total_questions': len(questions),
            'evaluated_questions': len(valid_results),
            'skipped_questions': len(results) - len(valid_results)
        }
        
        # Average all metrics
        metric_keys = ['ndcg@3', 'ndcg@5', 'ndcg@10', 
                      'recall@3', 'recall@5', 'recall@10',
                      'precision@3', 'precision@5', 'precision@10',
                      'mrr', 'map@10', 'hit_rate@5', 'latency_ms']
        
        for key in metric_keys:
            values = [r[key] for r in valid_results if key in r]
            aggregate[key] = np.mean(values) if values else 0.0
        
        # Per question type breakdown
        aggregate['by_question_type'] = {}
        unique_types = set(r.get('question_type', 'unknown') for r in valid_results)
        for qtype in unique_types:
            type_results = [r for r in valid_results if r.get('question_type') == qtype]
            if type_results:
                aggregate['by_question_type'][qtype] = {
                    'count': len(type_results),
                    'ndcg@5': np.mean([r['ndcg@5'] for r in type_results]),
                    'recall@5': np.mean([r['recall@5'] for r in type_results]),
                    'precision@5': np.mean([r['precision@5'] for r in type_results])
                }
        
        aggregate['per_question_results'] = results
        
        return aggregate


def load_ground_truth(gt_path: str) -> Tuple[List[Dict], List[Dict]]:
    """Load ground truth dataset"""
    with open(gt_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['questions'], data.get('metadata', {})


def load_chunks(chunks_path: str) -> List[Dict]:
    """Load chunks"""
    with open(chunks_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['chunks']


def save_results(results: Dict, output_path: str):
    """Save evaluation results"""
    print(f"\n💾 Saving results to {output_path}")
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Results saved")


def main():
    """Main execution"""
    base_dir = Path(__file__).parent.parent
    chunks_path = base_dir / "data" / "chunks.json"
    gt_path = base_dir / "data" / "ground_truth_dataset.json"
    indexes_dir = base_dir / "indexes"
    output_path = base_dir / "data" / "evaluation_results.json"
    
    # Check inputs
    if not chunks_path.exists():
        print(f"❌ Error: Chunks file not found")
        sys.exit(1)
    
    if not gt_path.exists():
        print(f"❌ Error: Ground truth file not found")
        sys.exit(1)
    
    # Load data
    print("📖 Loading data...")
    chunks = load_chunks(str(chunks_path))
    questions, metadata = load_ground_truth(str(gt_path))
    print(f"Loaded {len(chunks)} chunks and {len(questions)} questions")
    
    # Initialize evaluator
    print("\n🤖 Initializing evaluator...")
    evaluator = RetrievalEvaluator(indexes_dir, chunks)
    
    # Load all model indexes
    for model_key, model_config in MODELS.items():
        try:
            evaluator.load_model_index(model_key, model_config)
        except Exception as e:
            print(f"❌ Error loading {model_key}: {e}")
    
    # Evaluate all models
    all_results = {}
    
    for model_key in MODELS.keys():
        if model_key in evaluator.models:
            try:
                result = evaluator.evaluate_model(questions, model_key)
                all_results[model_key] = result
            except Exception as e:
                print(f"❌ Error evaluating {model_key}: {e}")
                import traceback
                traceback.print_exc()
    
    # Save results
    final_results = {
        'metadata': {
            'evaluation_date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_questions': len(questions),
            'models_evaluated': list(all_results.keys())
        },
        'models': all_results
    }
    
    save_results(final_results, str(output_path))
    
    # Print summary
    print("\n" + "="*60)
    print("📊 EVALUATION SUMMARY")
    print("="*60)
    
    for model_key, result in all_results.items():
        if 'error' not in result:
            print(f"\n{model_key}:")
            print(f"  NDCG@5:      {result['ndcg@5']:.4f}")
            print(f"  Recall@5:    {result['recall@5']:.4f}")
            print(f"  Precision@5: {result['precision@5']:.4f}")
            print(f"  MRR:         {result['mrr']:.4f}")
            print(f"  MAP@10:      {result['map@10']:.4f}")
            print(f"  Latency:     {result['latency_ms']:.2f} ms")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()

