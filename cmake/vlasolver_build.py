"""Give scikit-build-core a separate editable CMake cache per native configuration."""

import hashlib
import json
import os
import shutil

from scikit_build_core import build


def __getattr__(name):
    return getattr(build, name)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    settings = dict(config_settings or {})
    if "build-dir" not in settings and "SKBUILD_BUILD_DIR" not in os.environ:
        names = (
            "CMAKE_ARGS",
            "SKBUILD_CMAKE_ARGS",
            "CXX",
            "CXXFLAGS",
            "CMAKE_TOOLCHAIN_FILE",
            "CMAKE_GENERATOR",
            "CMAKE_PREFIX_PATH",
            "Kokkos_ROOT",
            "KokkosKernels_ROOT",
            "CUDA_ROOT",
            "NVCC_WRAPPER_DEFAULT_COMPILER",
        )
        inputs = {name: os.getenv(name) for name in names}
        inputs["compiler"] = shutil.which(os.getenv("CXX", "c++"))
        inputs["nvcc"] = shutil.which("nvcc")
        key = json.dumps([inputs, settings], sort_keys=True).encode()
        settings["build-dir"] = (
            "build-python/{wheel_tag}/{build_type}/"
            + hashlib.sha256(key).hexdigest()[:16]
        )
    return build.build_editable(wheel_directory, settings, metadata_directory)
