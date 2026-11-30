"""Evaluate field-level precision, recall, F1, classification accuracy, and time/page over the 50 golden documents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline.graph import DocumentIntelligencePipeline


def _values_match(pred: Any, exp: Any) -> bool:
    if isinstance(exp, float) or isinstance(pred, float):
        try:
            return abs(float(pred) - float(exp)) <= 0.05
        except (TypeError, ValueError):
            return False
    if isinstance(exp, list) and isinstance(pred, list):
        if len(exp) != len(pred):
            return False
        return all(_values_match(p, e) for p, e in zip(pred, exp))
    if isinstance(exp, dict) and isinstance(pred, dict):
        return all(k in pred and _values_match(pred[k], v) for k, v in exp.items())
    return str(pred).strip().lower() == str(exp).strip().lower()


def evaluate_golden(manifest_path: Path | None = None, use_docling: bool = False) -> Dict[str, Any]:
    mpath = manifest_path or (ROOT / "tests" / "golden" / "manifest.json")
    if not mpath.exists():
        from scripts.generate_golden import generate_golden_dataset

        mpath = generate_golden_dataset(mpath.parent)

    entries = json.loads(mpath.read_text(encoding="utf-8"))
    pipeline = DocumentIntelligencePipeline()

    tp = 0
    fp = 0
    fn = 0
    cls_correct = 0
    total_time = 0.0
    total_pages = 0

    for item in entries:
        fpath = mpath.parent / item["file"]
        state = pipeline.run_on_file(str(fpath), use_docling=use_docling)
        total_time += state.get("processing_time_seconds", 0.0)
        total_pages += state.get("page_count", 1)

        if state.get("doc_type") == item["doc_type"]:
            cls_correct += 1

        pred_data: Dict[str, Any] = state.get("extracted_data") or {}
        exp_data: Dict[str, Any] = item["expected"]

        for field, exp_val in exp_data.items():
            if exp_val is None:
                continue
            pred_val = pred_data.get(field)
            if pred_val is None or pred_val == "" or pred_val == []:
                fn += 1
            elif _values_match(pred_val, exp_val):
                tp += 1
            else:
                fp += 1
                fn += 1

        for field, pred_val in pred_data.items():
            if field not in exp_data and pred_val is not None:
                fp += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    report = {
        "total_documents": len(entries),
        "classification_accuracy": round(cls_correct / len(entries), 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "field_precision": round(precision, 4),
        "field_recall": round(recall, 4),
        "field_f1": round(f1, 4),
        "avg_time_per_page_seconds": round(total_time / max(total_pages, 1), 4),
    }
    return report


if __name__ == "__main__":
    summary = evaluate_golden(use_docling=False)
    print(json.dumps(summary, indent=2))
