# Vectorized Scientific Python & Linear Algebra

NumPy broadcasting, SVD/eigendecomposition and benchmarks against pure Python.

## Setup
```bash
pip install -r requirements.txt
python -m pytest -v
python -m benchmarks.run_benchmarks
```

## Contents
| File | What it does |
|---|---|
| `vlinalg/pure.py` | Loop-based baselines |
| `vlinalg/vectorized.py` | Broadcasting and vectorized versions |
| `vlinalg/decompositions.py` | Low-rank approximation, PCA (SVD and eigen), power iteration |
| `tests/` | Checks NumPy results against baselines and mathematical identities |
| `benchmarks/` | Timing and memory profiling (`tracemalloc`) |

## Key ideas
- **Vectorization** moves loops from the Python interpreter into compiled code.
- **Broadcasting** stretches size-1 axes so arrays of different shapes combine without loops.
- **Speed vs memory:** direct broadcasting for distances builds an `(m, n, d)` temporary. The dot-product identity avoids it, at some cost in precision for near-identical points.
- **PCA:** SVD of centred data avoids forming the covariance matrix, so it is numerically more stable than the eigen route.

## Results
See [results/benchmarks.md](results/benchmarks.md). Timings depend on the machine.
