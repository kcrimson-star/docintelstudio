"""Golden-file evaluation test over 50 labelled documents."""

from __future__ import annotations

from pathlib import Path

from scripts.eval_golden import evaluate_golden
from scripts.generate_golden import generate_golden_dataset


def test_50_golden_documents_precision_and_recall(tmp_path: Path) -> None:
    manifest = generate_golden_dataset(tmp_path / "golden")
    report = evaluate_golden(manifest_path=manifest, use_docling=False)

    assert report["total_documents"] == 50
    assert report["classification_accuracy"] >= 0.95
    assert report["field_precision"] >= 0.90
    assert report["field_recall"] >= 0.90
    assert report["avg_time_per_page_seconds"] >= 0.0
