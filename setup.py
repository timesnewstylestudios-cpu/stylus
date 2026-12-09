"""Optional Cython extensions.

``pip install -e .`` works without Cython: this file then registers no
extensions and Stylus uses the pure Python implementations. The extensions
are not compiled with /arch:AVX or -mavx, so a Celeron N4020 (SSE4.2, no AVX)
can load them when they are built with the default x64 toolchain.
"""

from setuptools import Extension, setup

extensions = []
try:
    from Cython.Build import cythonize
except ImportError:
    cythonize = None

if cythonize is not None:
    extensions = cythonize(
        [
            Extension("stylus._cy_features", ["src/stylus/cython/features.pyx"]),
            Extension("stylus._cy_replay", ["src/stylus/cython/replay_sample.pyx"]),
            Extension("stylus._cy_composite", ["src/stylus/cython/composite.pyx"]),
        ],
        compiler_directives={"language_level": "3"},
    )

setup(ext_modules=extensions)
