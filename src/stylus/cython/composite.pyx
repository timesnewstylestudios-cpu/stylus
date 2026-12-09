# cython: language_level=3, boundscheck=False, wraparound=False
"""In-place blend of a horizontal bar. Matches stylus.pure.composite."""


def blend_bar(unsigned char[:, :, :] rgb, int y0, int y1, int red, int green, int blue, double alpha):
    cdef int height = rgb.shape[0]
    cdef int width = rgb.shape[1]
    cdef int y, x
    cdef double keep
    if y1 <= y0 or alpha <= 0.0:
        return
    if y0 < 0:
        y0 = 0
    if y1 > height:
        y1 = height
    keep = 1.0 - alpha
    for y in range(y0, y1):
        for x in range(width):
            rgb[y, x, 0] = <unsigned char>(rgb[y, x, 0] * keep + red * alpha)
            rgb[y, x, 1] = <unsigned char>(rgb[y, x, 1] * keep + green * alpha)
            rgb[y, x, 2] = <unsigned char>(rgb[y, x, 2] * keep + blue * alpha)
