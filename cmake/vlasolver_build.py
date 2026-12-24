"""Give scikit-build-core a separate editable CMake cache per native configuration."""

import hashlib
import json
import os
import shutil
import tomllib
from pathlib import Path

from scikit_build_core import build


def __getattr__(name):
    return getattr(build, name)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    settings = dict(config_settings or {})
    if "build-dir" not in settings and "SKBUILD_BUILD_DIR" not in os.environ:
        # Use the same environment inputs that invalidate uv's editable install.
        tool = tomllib.loads(Path("pyproject.toml").read_text())["tool"]
        names = [key["env"] for key in tool["uv"]["cache-keys"] if "env" in key]
        inputs = {name: os.getenv(name) for name in names}
        inputs["compiler"] = shutil.which(os.getenv("CXX", "c++"))
        inputs["nvcc"] = shutil.which("nvcc")
        key = json.dumps([inputs, settings], sort_keys=True).encode()
        settings["build-dir"] = "build-python/{wheel_tag}/{build_type}/" + hashlib.sha256(key).hexdigest()[:16]
    return build.build_editable(wheel_directory, settings, metadata_directory)
