"""Configurable output layout (never hardcoded to one machine).

Root resolution order: explicit argument > $MAPK_DATA_ROOT > ./MAPK_Twin_Data
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    root: Path

    @classmethod
    def resolve(cls, root=None) -> "Layout":
        return cls(Path(root or os.environ.get("MAPK_DATA_ROOT") or "MAPK_Twin_Data"))

    raw = property(lambda s: s.root / "01_Raw_Source_Data")
    processed = property(lambda s: s.root / "02_Processed_Data")
    annotation = property(lambda s: s.root / "03_Mutation_Annotation")
    inputs = property(lambda s: s.root / "04_Boolean_Model_Inputs")
    qc = property(lambda s: s.root / "06_Quality_Control")
    docs = property(lambda s: s.root / "07_Documentation")

    def study_dir(self, study: str) -> Path:
        return self.raw / study

    def ensure(self) -> "Layout":
        for p in (self.raw, self.processed, self.annotation, self.inputs, self.qc, self.docs):
            p.mkdir(parents=True, exist_ok=True)
        return self
