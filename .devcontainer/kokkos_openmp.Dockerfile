# CPU-only (OpenMP + Serial) build and test image for vlasolver: CI and local tests.
#
# Twin of kokkos_openmp.def (same steps, same versions). Keep the two in sync.
# Built and pushed to ghcr.io/huntfeng/vlasolver-ci by .github/workflows/ci-image.yml.
#
# Contains only third-party dependencies; vlasolver itself is checked out at run time.
# Python packages are NOT baked in: `uv sync` installs them at run time (cached), so a
# pyproject.toml change never requires rebuilding this image.
#
# Apptainer users can convert it:
#   apptainer pull docker://ghcr.io/huntfeng/vlasolver-ci:openmp
FROM ubuntu:24.04

LABEL org.opencontainers.image.source="https://github.com/HuntFeng/vlasolver" \
      org.opencontainers.image.description="vlasolver CPU (OpenMP) build and test environment" \
      org.opencontainers.image.authors="HuntFeng"

ARG HDF5_VERSION=1.14.5
ARG HIGHFIVE_VERSION=2.10.1
ARG KOKKOS_VERSION=4.5.01

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# core tools
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        wget \
        build-essential \
        cmake \
        git \
        ripgrep \
        libinih-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /tmp

# hdf5
RUN wget -q https://github.com/HDFGroup/hdf5/releases/download/hdf5_${HDF5_VERSION}/hdf5-${HDF5_VERSION}.tar.gz && \
    tar -xzf hdf5-${HDF5_VERSION}.tar.gz && \
    cmake -S hdf5-${HDF5_VERSION} -B hdf5-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DHDF5_ENABLE_ZLIB_SUPPORT=Off \
        -DHDF5_ENABLE_SZIP_SUPPORT=Off \
        -DBUILD_TESTING=Off && \
    cmake --build hdf5-build --parallel "$(nproc)" && \
    cmake --install hdf5-build --prefix /usr/local && \
    rm -rf /tmp/*

# highfive for easier hdf5 usage
RUN wget -q https://github.com/BlueBrain/HighFive/archive/refs/tags/v${HIGHFIVE_VERSION}.tar.gz -O highfive.tar.gz && \
    tar -xzf highfive.tar.gz && \
    cmake -S HighFive-${HIGHFIVE_VERSION} -B highfive-build \
        -DHIGHFIVE_USE_BOOST=Off \
        -DHIGHFIVE_EXAMPLES=Off \
        -DHIGHFIVE_UNIT_TESTS=Off && \
    cmake --build highfive-build --parallel "$(nproc)" && \
    cmake --install highfive-build --prefix /usr/local && \
    rm -rf /tmp/*

# kokkos, host backends only. No Kokkos_ARCH_* flag, so binaries run on any x86-64 machine.
RUN wget -q https://github.com/kokkos/kokkos/releases/download/${KOKKOS_VERSION}/kokkos-${KOKKOS_VERSION}.tar.gz && \
    tar -xzf kokkos-${KOKKOS_VERSION}.tar.gz && \
    cmake -S kokkos-${KOKKOS_VERSION} -B kokkos-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_STANDARD=20 \
        -DCMAKE_POSITION_INDEPENDENT_CODE=On \
        -DKokkos_ENABLE_OPENMP=On \
        -DKokkos_ENABLE_SERIAL=On \
        -DKokkos_ENABLE_DEPRECATED_CODE_4=Off && \
    cmake --build kokkos-build --parallel "$(nproc)" && \
    cmake --install kokkos-build --prefix /usr/local && \
    rm -rf /tmp/*

# kokkos-kernels for sparse matrix support
RUN wget -q https://github.com/kokkos/kokkos-kernels/releases/download/${KOKKOS_VERSION}/kokkos-kernels-${KOKKOS_VERSION}.tar.gz && \
    tar -xzf kokkos-kernels-${KOKKOS_VERSION}.tar.gz && \
    cmake -S kokkos-kernels-${KOKKOS_VERSION} -B kernels-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_STANDARD=20 \
        -DCMAKE_POSITION_INDEPENDENT_CODE=On \
        -DKokkos_ROOT=/usr/local \
        -DKokkosKernels_ENABLE_EXPERIMENTAL=On && \
    cmake --build kernels-build --parallel "$(nproc)" && \
    cmake --install kernels-build --prefix /usr/local && \
    rm -rf /tmp/*

# uv and Python 3.14, installed system-wide so they work for any user
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh && \
    uv python install 3.14 && \
    chmod -R a+rX /opt/uv && \
    rm -rf /root/.cache

ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=.venv-openmp \
    OMP_PROC_BIND=spread \
    OMP_PLACES=threads

WORKDIR /
