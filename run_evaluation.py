#!/usr/bin/env python3
"""
Evaluation Pipeline Runner
Orchestrates the complete embedding model evaluation workflow.

This script executes three main steps:
1. embedding_indexer.py - Creates FAISS indexes for all models
2. retrieval_evaluator.py - Evaluates retrieval performance
3. report_generator.py - Generates comprehensive report with visualizations

Prerequisites:
- data/chunks.json - Pre-chunked document data
- data/ground_truth_dataset.json - Questions with relevance judgments

Outputs:
- indexes/* - FAISS indexes for each model
- outputs/evaluation_report.md - Main evaluation report
- outputs/*.png - Performance visualization charts
- outputs/per_question_analysis.csv - Detailed per-question results
"""

import sys
import subprocess
from pathlib import Path


def run_step(script_name: str) -> bool:
    """
    Execute a pipeline step.
    
    Args:
        script_name: Name of the Python script to run
        
    Returns:
        bool: True if step succeeded, False otherwise
    """
    base_dir = Path(__file__).parent
    script_path = base_dir / "src" / script_name
    
    print(f"\n{'='*60}")
    print(f"Running: {script_name}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(base_dir)
    )
    
    return result.returncode == 0


def main():
    """Execute the complete evaluation pipeline."""
    base_dir = Path(__file__).parent
    
    # Verify required input files exist
    required_files = [
        base_dir / "data" / "chunks.json",
        base_dir / "data" / "ground_truth_dataset.json"
    ]
    
    missing = [f.name for f in required_files if not f.exists()]
    if missing:
        print(f"❌ Error: Missing required files: {missing}")
        print("Please ensure data/chunks.json and data/ground_truth_dataset.json exist.")
        return 1
    
    print("\n🚀 Starting Embedding Model Evaluation Pipeline\n")
    
    # Execute pipeline steps in sequence
    steps = [
        "embedding_indexer.py",      # Step 1: Build FAISS indexes
        "retrieval_evaluator.py",    # Step 2: Evaluate retrieval
        "report_generator.py"        # Step 3: Generate report
    ]
    
    for step in steps:
        if not run_step(step):
            print(f"\n❌ Pipeline failed at step: {step}")
            return 1
    
    print("\n" + "="*60)
    print("✅ Evaluation Pipeline Completed Successfully!")
    print("="*60)
    print("\n📊 Output Files:")
    print("   Main Report:     outputs/evaluation_report.md")
    print("   Visualizations:  outputs/*.png (4 charts)")
    print("   Detailed Data:   outputs/per_question_analysis.csv")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

