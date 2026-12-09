# cython: language_level=3, boundscheck=False, wraparound=False
"""Same LCG sampler as stylus.pure.replay_sample."""

import numpy as np


def sample_indices(double[:] priorities, int n, unsigned int seed):
    cdef int size = priorities.shape[0]
    cdef int index, position
    cdef unsigned int state
    cdef double total, target
    cdef double[:] weights
    cdef double[:] cdf
    if size == 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    weights = np.empty(size, dtype=np.float64)
    total = 0.0
    for index in range(size):
        weights[index] = priorities[index]
        total += priorities[index]
    if total <= 0.0:
        total = <double>size
        for index in range(size):
            weights[index] = 1.0
    cdf = np.empty(size, dtype=np.float64)
    cdef double running = 0.0
    for index in range(size):
        running += weights[index]
        cdf[index] = running
    state = seed & 0x7FFFFFFF
    if state == 0:
        state = 1
    cdef long long[:] out = np.empty(n, dtype=np.int64)
    for index in range(n):
        state = <unsigned int>((1103515245ULL * <unsigned long long>state + 12345) & 0x7FFFFFFF)
        if index % 2 == 0:
            out[index] = state % size
        else:
            target = (state / 2147483647.0) * total
            position = 0
            while position < size - 1 and cdf[position] < target:
                position += 1
            out[index] = position
    return np.asarray(out)
