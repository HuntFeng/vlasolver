import os
import shlex

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--update-references",
        action="store_true",
        help="regenerate tests/reference/*.json from the current build instead of comparing",
    )
    parser.addoption(
        "--runner",
        default=os.environ.get("VLASOLVER_RUNNER", ""),
        help="command prefix used to launch executables, e.g. "
        "'srun --ntasks=1' (env: VLASOLVER_RUNNER)",
    )
    parser.addoption(
        "--rtol",
        type=float,
        default=float(os.environ.get("VLASOLVER_RTOL", "1e-8")),
        help="relative tolerance for checksum comparison (env: VLASOLVER_RTOL)",
    )


@pytest.fixture(scope="session")
def update_references(request) -> bool:
    return request.config.getoption("--update-references")


@pytest.fixture(scope="session")
def runner(request) -> list[str]:
    return shlex.split(request.config.getoption("--runner"))


@pytest.fixture(scope="session")
def rtol(request) -> float:
    return request.config.getoption("--rtol")
