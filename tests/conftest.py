import pytest

from forcetrace.prepare import build
from forcetrace.storage import Development


@pytest.fixture(scope="session")
def dev(tmp_path_factory):
    directory = tmp_path_factory.mktemp("development")
    build(directory)
    return Development(directory)


@pytest.fixture(scope="session")
def isolated(tmp_path_factory):
    directory = tmp_path_factory.mktemp("injection")
    build(directory, fixture=True)
    return Development(directory)
