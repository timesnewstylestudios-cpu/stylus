# cython: language_level=3, boundscheck=False, wraparound=False
"""Grayscale mean, standard deviation, and horizontal edge energy."""


def image_stats(unsigned char[:, :] gray):
    cdef int height = gray.shape[0]
    cdef int width = gray.shape[1]
    cdef int y, x
    cdef long long total = 0
    cdef long long edge_sum = 0
    cdef double mean, var_sum, diff
    cdef int count
    if height == 0 or width == 0:
        return 0.0, 0.0, 0.0
    for y in range(height):
        for x in range(width):
            total += gray[y, x]
    count = height * width
    mean = total / <double>count
    var_sum = 0.0
    for y in range(height):
        for x in range(width):
            diff = gray[y, x] - mean
            var_sum += diff * diff
        if width > 1:
            for x in range(width - 1):
                edge_sum += abs(<int>gray[y, x + 1] - <int>gray[y, x])
    if width < 2:
        edge = 0.0
    else:
        edge = edge_sum / <double>(height * (width - 1))
    return mean, (var_sum / count) ** 0.5, edge
