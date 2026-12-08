# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical reductions for five-metric selection and validation diagnostics."""

import math

import numpy as np

METRICS = ("fid", "precision", "recall", "clip_score", "pick_score")


def oriented(raw):
    values = {name: float(raw[name]) for name in METRICS}
    if not all(math.isfinite(x) for x in values.values()):
        raise ValueError("incomplete or non-finite metric table")
    values["fid"] *= -1
    return values


def score(raw, bounds):
    values = oriented(raw)
    norm = {name: (values[name] - lo) / (hi - lo) if hi != lo else None for name, (lo, hi) in bounds.items()}
    active = [v for v in norm.values() if v is not None]
    return norm, sum(active) / len(active) if active else 0.0


def select(table, scales):
    if set(table) != set(scales):
        raise ValueError("candidate scales differ")
    rows = [oriented(table[w]) for w in scales]
    bounds = {name: (min(r[name] for r in rows), max(r[name] for r in rows)) for name in METRICS}
    results = {}
    for w in scales:
        norm, total = score(table[w], bounds)
        results[w] = dict(raw=table[w], normalized=norm, score=total)
    best = min(scales, key=lambda w: (-results[w]["score"], w))
    return dict(
        bounds=bounds,
        active_metrics=[k for k, (a, b) in bounds.items() if a != b],
        candidates=results,
        best_cfg=best,
        tie_break="smallest CFG",
    )


def sums(student, guided, cond):
    arrays = [np.asarray(x, dtype=np.float32) for x in (student, guided, cond)]
    if len({x.shape for x in arrays}) != 1 or not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("invalid velocity tensors")
    student, guided, cond = arrays
    delta_s, delta_g = student - cond, guided - cond

    def inner(a, b):
        return np.sum(a * b, dtype=np.float64)

    return np.array(
        [
            student.size,
            inner(student - guided, student - guided),
            inner(delta_s, delta_s),
            inner(delta_g, delta_g),
            inner(delta_s, delta_g),
        ],
        dtype=np.float64,
    )


def diagnostics(total):
    n, error, ss, gg, dot = map(float, total)
    if n <= 0:
        raise ValueError("empty diagnostics")
    return dict(
        mse=error / n,
        relative_mse=error / gg if gg else None,
        projection=dot / gg if gg else None,
        cosine=dot / math.sqrt(ss * gg) if ss * gg else None,
        orthogonal_error=max(0.0, ss - dot * dot / gg) / gg if gg else None,
    )
