"""Native contact kernels and their interpreter-specific extension bundle.

Local and distributed nodal-contact bindings share the headers in this
directory. Numerical arithmetic lives in imppy/cpp/numerics_cpp/.
imppy/tools/install_native.py builds the single _contact_cpp extension in
its ABI directory. imppy/contact/kernels.py admits that source-matching
extension and exposes the ContactKernels bundle.
"""

from imppy.cpp._native_layout import package_path as _package_path

__path__ = [_package_path(__file__)]
