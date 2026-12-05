"""Face gallery and identity matching (numpy only — no OpenCV needed)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


@dataclass
class Match:
    student_id: Optional[str]       # accepted identity, None = unknown
    score: float                    # cosine similarity to the best candidate
    best_candidate: Optional[str]   # best candidate even when rejected
    second_score: float             # best score among *other* students


class FaceGallery:
    """All enrolled embeddings. A student's score is the max similarity over their embeddings."""

    def __init__(self, records: Iterable[Tuple[str, np.ndarray]] = ()):
        ids, vecs = [], []
        for sid, vec in records:
            ids.append(str(sid))
            vecs.append(normalize(vec))
        self.labels: List[str] = sorted(set(ids))
        index = {label: i for i, label in enumerate(self.labels)}
        self.owner = np.array([index[s] for s in ids], dtype=np.int64)
        self.matrix = np.stack(vecs).astype(np.float32) if vecs else np.zeros((0, 0), np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def n_embeddings(self) -> int:
        return int(self.matrix.shape[0])

    def scores(self, embeddings: np.ndarray) -> np.ndarray:
        """(F, D) faces -> (F, P) best similarity of every face to every student."""
        E = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        if not self.labels:
            return np.zeros((E.shape[0], 0), np.float32)
        sims = E @ self.matrix.T                                  # (F, N)
        best_t = np.full((len(self.labels), E.shape[0]), -1.0, np.float32)
        np.maximum.at(best_t, self.owner, sims.T)                 # group-max per student
        return best_t.T

    def identify(self, embeddings: np.ndarray, threshold: float,
                 min_margin: float = 0.0, unique: bool = True) -> List[Match]:
        """Match each face to a student or None.

        unique=True: faces in one frame are distinct people, so a student can be
        claimed by only one face (the highest-scoring); the others become unknown.
        """
        S = self.scores(embeddings)
        F, P = S.shape
        if P == 0:
            return [Match(None, 0.0, None, -1.0) for _ in range(F)]
        order = np.argsort(-S, axis=1)
        rows = np.arange(F)
        best = S[rows, order[:, 0]]
        second = S[rows, order[:, 1]] if P > 1 else np.full(F, -1.0, np.float32)
        eligible = (best >= threshold) & ((best - second) >= min_margin)

        assigned: List[Optional[int]] = [None] * F
        if unique:
            claims = sorted(((float(best[f]), f) for f in range(F) if eligible[f]), reverse=True)
            taken = set()
            for _, f in claims:
                p = int(order[f, 0])
                if p not in taken:
                    assigned[f] = p
                    taken.add(p)
        else:
            for f in range(F):
                if eligible[f]:
                    assigned[f] = int(order[f, 0])

        out = []
        for f in range(F):
            cand = self.labels[int(order[f, 0])]
            sid = self.labels[assigned[f]] if assigned[f] is not None else None
            out.append(Match(sid, float(best[f]), cand, float(second[f])))
        return out
