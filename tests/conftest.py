import os

import pytest

from harness.core.events import EventStore
from harness.fhir.store import FhirStore
from harness.fhir.synth import make_cases
from harness.policies.engine import DEFAULT_POLICY, Policy


@pytest.fixture(scope="session")
def policy():
    return Policy.load(DEFAULT_POLICY)


@pytest.fixture(scope="session")
def cases(policy):
    return make_cases(16, seed=0, policy=policy)


@pytest.fixture(scope="session")
def store(cases):
    s = FhirStore()
    for c in cases:
        s.add_bundle(c.bundle)
    return s


@pytest.fixture
def events():
    return EventStore()


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_MODEL_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run Hugging Face model tests")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)
