# Third-party code and notices

The source distribution includes the following code and attribution records.

| Component                                          | Source and license                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PIQP                                               | [License](regncontrol/cpp/piqp/LICENSE) and [source provenance](regncontrol/cpp/piqp/PROVENANCE.json)                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| LDL-derived factorization within PIQP              | The [ldlt.hpp](regncontrol/cpp/piqp/include/piqp/sparse/ldlt.hpp) and [ldlt.tpp](regncontrol/cpp/piqp/include/piqp/sparse/ldlt.tpp) headers declare BSD-2-Clause and retain EPFL and Timothy A. Davis copyrights. The separate [LDL notice](regncontrol/cpp/piqp/include/piqp/sparse/LDL_License.txt) declares LGPL-2.1-or-later for LDL and states that other licences are available. Both upstream declarations are retained; the notice is accompanied by the [complete LGPL 2.1 text](regncontrol/cpp/piqp/include/piqp/sparse/LGPL-2.1.txt). |
| Eigen-derived dense LDLT factorization within PIQP | [ldlt_no_pivot.hpp](regncontrol/cpp/piqp/include/piqp/dense/ldlt_no_pivot.hpp) retains the Eigen and EPFL copyrights, its [MPL-2.0 notice](https://www.mozilla.org/en-US/MPL/2.0/), and the accompanying PIQP BSD-2-Clause header.                                                                                                                                                                                                                                                                                                                |
| ghc::filesystem within PIQP                        | Steffen Schümann's copyright and full MIT notice are retained in [ghc_filesystem.hpp](regncontrol/cpp/piqp/include/piqp/utils/ghc_filesystem.hpp).                                                                                                                                                                                                                                                                                                                                                                                                |
| tl::optional within PIQP                           | Sy Brand's [tl_optional.hpp](regncontrol/cpp/piqp/include/piqp/utils/tl_optional.hpp) retains its CC0 dedication notice and [CC0-1.0 license link](https://creativecommons.org/publicdomain/zero/1.0/).                                                                                                                                                                                                                                                                                                                                           |
| eigen-matio adaptation within PIQP                 | [eigen_matio.hpp](regncontrol/cpp/piqp/include/piqp/utils/eigen_matio.hpp) retains Michael Tesch's and EPFL's copyrights, its [MPL-2.0 notice](https://www.mozilla.org/en-US/MPL/2.0/), and the accompanying PIQP license header.                                                                                                                                                                                                                                                                                                                 |

The PIQP provenance record identifies its upstream revision and local
adaptations. Keep the bundled notices with redistributed sources.

The LDL file headers and separate notice reproduce the declarations in the
[pinned upstream PIQP release](https://github.com/PREDICT-EPFL/piqp/tree/dfb7881f850b0e39e4b40db9257399dcfdb81efc/include/piqp/sparse).
The first-party IMPPY licence does not replace these grants or ownership notices.

## Runtime dependencies

IMPPY runs in the wound-composite reference image `dolfiny/dolfiny:nightly`
with a few additions. The image and the additions provide external packages
under their respective licences; none of them is bundled in IMPPY's source
distribution. The packages IMPPY uses are:

- **Scientific stack:** Python, DOLFINx, Basix, FFCx, UFL, DOLFINy, Gmsh,
  PETSc, Open MPI, METIS (PETSc's), NumPy/SciPy and HDF5/h5py.
- **Supporting packages:** threadpoolctl, Matplotlib and PyVista/VTK.
- **Native builds:** Eigen, pybind11, GMP, Boost, a C/C++ toolchain, CMake
  and Ninja.

In a source checkout, `container/install-imppy.sh` lists the additions to
DOLFINy's image. The Apptainer definition `container/imppy-dev.def` runs
that installer.
