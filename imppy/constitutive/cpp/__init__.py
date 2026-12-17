"""Optional C++ plasticity kernels (execution.use_cpp, make native)."""

from imppy.cpp._native_layout import package_path as _package_path

__path__ = [_package_path(__file__)]
