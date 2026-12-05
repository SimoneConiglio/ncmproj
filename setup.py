"""Builds the optional C++/OpenMP extension ncmproj._core.

OpenMP flags depend on the compiler: ``/openmp`` with MSVC, ``-fopenmp`` with GCC /
clang on Linux; on macOS (Apple clang has no OpenMP) the extension is built
single-threaded. ``NCMPROJ_NO_OPENMP=1`` disables OpenMP, ``NCMPROJ_NO_CPP=1``
skips the extension. If the build fails (no compiler), the package installs in
pure Python with the same results.
"""
import os
import sys

from setuptools import setup

ext_modules, cmdclass = [], {}
try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    class OptionalBuildExt(build_ext):
        def build_extensions(self):
            msvc = self.compiler.compiler_type == "msvc"
            use_omp = not os.environ.get("NCMPROJ_NO_OPENMP") and sys.platform != "darwin"
            for ext in self.extensions:
                if msvc:
                    ext.extra_compile_args += ["/O2"] + (["/openmp"] if use_omp else [])
                else:
                    ext.extra_compile_args += ["-O3"] + (["-fopenmp"] if use_omp else [])
                    ext.extra_link_args += ["-fopenmp"] if use_omp else []
            super().build_extensions()

        def run(self):
            try:
                super().run()
            except Exception as exc:  # pragma: no cover
                if os.environ.get("NCMPROJ_REQUIRE_CPP"):
                    raise
                print(f"WARNING: C++ extension not built ({exc}); using the Python backend")

    if not os.environ.get("NCMPROJ_NO_CPP"):
        ext_modules = [Pybind11Extension("ncmproj._core", ["cpp/ncm_core.cpp"], cxx_std=17)]
        cmdclass = {"build_ext": OptionalBuildExt}
except ImportError:
    pass

setup(ext_modules=ext_modules, cmdclass=cmdclass)
