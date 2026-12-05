"""scaling.py -- dense vs sparse memory and time.   [NOT IMPLEMENTED]

PLANNED
    Grow the node count at constant average degree; record adjacency memory
    (R*C*4 bytes dense vs CSRMatrix.nbytes) and SpMM time for:
        dense matmul, numpy reference, C++ CPU, CUDA naive, CUDA load-balanced.
    Produce our own plots for the report, and note where the dense version runs out of memory.
"""
