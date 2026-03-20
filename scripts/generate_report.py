#!/usr/bin/env python
# scripts/generate_report.py

from pathlib import Path
import json
from datetime import datetime

def generate_report():
    """Generate a comprehensive evaluation report"""
    
    # Find latest evaluation results
    eval_dirs = list(Path("evaluation_results").glob("test_eval_*"))
    if not eval_dirs:
        print("No evaluation results found. Run evaluate_test_set.py first.")
        return
    
    latest_eval = max(eval_dirs, key=lambda x: x.stat().st_mtime)
    results_file = latest_eval / "evaluation_results.json"
    
    with open(results_file) as f:
        results = json.load(f)
    
    # Generate report
    report = f"""# Compliance Guard LLM - Test Set Evaluation Report

## Overview
- **Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **Model**: Llama-3-8B with QLoRA fine-tuning
- **Test Set Size**: {len(results['overall'])} examples (estimated)

## Overall Performance

| Metric | Score |
|--------|-------|
| Exact Match Accuracy | {results['overall']['exact_match']:.2f}% |
| Average F1 Score | {results['overall']['avg_f1']:.2f}% |
| Average ROUGE-L | {results['overall']['avg_rouge_l']:.2f}% |

## Performance by Source

| Source | Exact Match | F1 Score | ROUGE-L |
|--------|------------|----------|---------|
"""
    
    for source, metrics in results['by_source'].items():
        report += f"| {source} | {metrics['exact_match']:.2f}% | {metrics['avg_f1']:.2f}% | {metrics['avg_rouge_l']:.2f}% |\n"
    
    report += """
## Top Performing Tasks
"""
    
    # Sort tasks by performance
    sorted_tasks = sorted(results['by_task'].items(), 
                         key=lambda x: x[1]['exact_match'], 
                         reverse=True)[:10]
    
    for task, metrics in sorted_tasks:
        report += f"- **{task}**: {metrics['exact_match']:.2f}% exact match\n"
    
    # Save report
    report_path = latest_eval / "evaluation_report.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"✅ Report generated: {report_path}")
    print("\n" + report)

if __name__ == "__main__":
    generate_report()