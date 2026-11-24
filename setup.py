"""Builds the optional C++/OpenMP extension ncmproj._core.
If the build fails (no compiler), the package installs in pure Python."""
from setuptools import setup

ext_modules, cmdclass = [], {}
try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    class OptionalBuildExt(build_ext):
        def run(self):
            try:
                super().run()
            except Exception as exc:  # pragma: no cover
                print(f"WARNING: C++ extension not built ({exc}); using the Python backend")

        def build_extension(self, ext):
            try:
                super().build_extension(ext)
            except Exception as exc:  # pragma: no cover
                print(f"WARNING: C++ extension not built ({exc}); using the Python backend")

    ext_modules = [Pybind11Extension("ncmproj._core", ["cpp/ncm_core.cpp"], cxx_std=17,
                                     extra_compile_args=["-O3", "-fopenmp"], extra_link_args=["-fopenmp"])]
    cmdclass = {"build_ext": OptionalBuildExt}
except ImportError:
    pass

setup(ext_modules=ext_modules, cmdclass=cmdclass)
