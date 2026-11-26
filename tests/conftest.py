import pytest

from csgen.config import load_config
from csgen.run import generate


def crossing_cfg(duration_min=20):
    block = dict(type="crossing", id="crossing", at=[20.0, -10.0], intensity=0.5)
    return load_config({"name": "t", "duration_min": duration_min, "airspace": {}, "options": {}, "blocks": [block]})


@pytest.fixture(scope="session")
def crossing_run():
    return generate(crossing_cfg())
