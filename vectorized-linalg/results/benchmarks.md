Python 3.13.1, NumPy 2.5.5, AMD64

## Speed (best of 5)

| Operation | Size | Pure Python (ms) | NumPy (ms) | Speedup |
|---|---|---|---|---|
| matmul | 50x50 | 6.20 | 0.012 | 500x |
| matmul | 100x100 | 46.93 | 0.159 | 296x |
| matmul | 200x200 | 369.03 | 0.805 | 458x |
| pairwise_distances | 100x100, d=8 | 28.71 | 0.643 | 45x |
| pairwise_distances | 500x500, d=8 | 323.21 | 9.510 | 34x |
| standardize | 1000x10 | 1.81 | 0.099 | 18x |
| standardize | 10000x10 | 20.86 | 1.506 | 14x |

## Memory: pairwise distances, 1000x1000, d=32

| Method | Peak (MB) | Time (ms) |
|---|---|---|
| pairwise_distances | 272 | 110.5 |
| pairwise_distances_lowmem | 24 | 11.6 |
