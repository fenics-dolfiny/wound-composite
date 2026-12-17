.PHONY: all format prettier typos ruff check gitleaks bandit mypy venv install test test-core test-mpi coverage \
        native check-native check-native-threads check-mpi-runtime check-install check-install-mpi \
        check-features check-features-mpi check-lending

PYTHON ?= python
COVERAGE_REPORT ?= /dev/null
# Extra installer options, for example NATIVE_ARGS="--domain contact --jobs 4".
NATIVE_ARGS ?=
THREADS ?= 2
MPIRUN ?= mpirun -n 3 --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe
BLAS_ENV = BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LENDING_ENV = OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
PYTEST = $(PYTHON) -B -m pytest -v
# Each MPI rank runs its own pytest session: no xdist workers, no shared cache.
MPI_PYTHON ?= $(PYTHON) -B
MPI_PYTEST = $(MPIRUN) $(MPI_PYTHON) -m pytest -v -p no:cacheprovider

all: format check test

format: prettier typos ruff

prettier:
	npx prettier . --check --plugin prettier-plugin-toml

typos:
	uv run typos .

ruff:
	uv run ruff format --check
	uv run ruff check

check: gitleaks bandit mypy

gitleaks:
	gitleaks detect --source . --redact

bandit:
	$(PYTHON) -m bandit --severity-level medium -r wound_composite imppy test

# A new venv inherits system packages but misses the image's own Python
# environment. Make that directory visible without copying MPI libraries.
venv:
	mkdir venv
	$(PYTHON) -m venv --system-site-packages --without-pip venv
	site=$$(venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))') && \
	$(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$$site/dolfinx.pth"

install:
	$(PYTHON) -m pip install -e .

mypy: install
	$(PYTHON) -m mypy -p wound_composite -p imppy
	# Each pytest tree has its own conftest and local fixture modules.
	$(PYTHON) -m mypy test/core
	$(PYTHON) -m mypy test/imppy

native:
	$(PYTHON) -B -m imppy.tools.install_native $(NATIVE_ARGS)

check-native:
	$(BLAS_ENV) $(PYTHON) -B -m imppy.tools.install_native --check-only

check-native-threads:
	$(BLAS_ENV) OMP_WAIT_POLICY=PASSIVE $(PYTHON) -B -m imppy.tools.check_native_threads --threads $(THREADS)

check-mpi-runtime:
	$(MPIRUN) hostname
	$(BLAS_ENV) $(MPIRUN) $(MPI_PYTHON) -X faulthandler -m mpi4py.bench helloworld

test: install native
	$(BLAS_ENV) $(PYTHON) -B -P -m pytest -n auto

test-core: install
	$(BLAS_ENV) $(PYTHON) -B -P -m pytest -n auto test/core

# Run each three-rank job separately, even with parallel make.
test-mpi: native
	$(MAKE) check-install-mpi
	$(MAKE) check-features-mpi
	$(MAKE) check-lending

coverage: install native
	+$(BLAS_ENV) PYTHON="$(PYTHON)" MAKE="$(MAKE)" bash test/imppy/coverage.sh "$(firstword $(MAKEFILE_LIST))"

check-install:
	$(BLAS_ENV) $(PYTEST) test/imppy/test_installation.py

check-install-mpi:
	$(BLAS_ENV) $(LENDING_ENV) $(MPI_PYTEST) test/imppy/test_installation.py test/imppy/test_mpi_startup.py

check-features:
	$(BLAS_ENV) $(PYTEST) test/imppy/test_features.py

check-features-mpi:
	$(BLAS_ENV) $(LENDING_ENV) $(MPI_PYTEST) test/imppy/test_features.py

check-lending:
	$(BLAS_ENV) $(LENDING_ENV) $(MPI_PYTEST) test/imppy/test_native_lending.py
