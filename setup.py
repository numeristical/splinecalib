"""Build configuration for the compiled extension of splinecalib.

All project metadata lives in pyproject.toml; this file only declares the
Cython extension module, which is compiled from its .pyx source at build time.
"""

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

extensions = [
    Extension(
        "splinecalib.loss_fun_c",
        ["splinecalib/loss_fun_c.pyx"],
        include_dirs=[numpy.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )
]

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": "3"},
    ),
)
