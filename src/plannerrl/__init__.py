"""PlannerRL Lab: planning-style training and evaluation on simulated driving data.

Phase 1 is the scenario dataset and curation pipeline. Phase 2 trains a
scenario-type baseline on the curated train split and evaluates it on the
held-out test split. Phase 3 is a C++ harness that reloads that baseline and
reports accuracy and latency. The failure analysis and design notes live in
``docs/failure_analysis.md`` and ``NOTES.md``.
"""

from __future__ import annotations

__version__ = "0.4.0"


def build_dataset(num_per_type: int = 20, dataset_seed: int = 0, split_seed: int = 0):
    """Generate a seeded dataset and curate it into train/val/test splits."""
    from plannerrl.cli import build_dataset as _build_dataset

    return _build_dataset(
        num_per_type=num_per_type,
        dataset_seed=dataset_seed,
        split_seed=split_seed,
    )
