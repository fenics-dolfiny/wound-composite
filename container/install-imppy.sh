#!/bin/sh
# Run as root inside dolfiny/dolfiny:nightly. CI and the development
# container can request additional apt packages as arguments.
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get -y install --no-install-recommends libgmp-dev python3-h5py python3-h5py-mpi "$@"
if dpkg-query -W -f='${db:Status-Status}' python3-h5py-serial 2>/dev/null | grep -qx installed; then
    echo "Remove python3-h5py-serial to use the same MPI HDF5 as DOLFINx." >&2
    exit 1
fi
python -m pip install --no-cache-dir "pybind11>=3.0.3" threadpoolctl
python -c 'import h5py; assert h5py.get_config().mpi, h5py.__file__'
