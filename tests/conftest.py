import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["EMBEDDER"] = "hash"          # tests are deterministic + offline

from drone_agent.embeddings import HashEmbedder  # noqa: E402
from drone_agent.index import FrameIndex  # noqa: E402
from drone_agent.pipeline import SecurityPipeline  # noqa: E402
from drone_agent.simulator import PatrolSimulator  # noqa: E402
from drone_agent.site import Site  # noqa: E402


@pytest.fixture(scope="session")
def site():
    return Site.load()


@pytest.fixture(scope="session")
def frames(site):
    return list(PatrolSimulator(site, seed=7).frames())


@pytest.fixture(scope="session")
def day_run(site, frames, tmp_path_factory):
    """Full simulated day processed once; shared by end-to-end tests."""
    db = tmp_path_factory.mktemp("idx") / "index.db"
    pipe = SecurityPipeline(site, FrameIndex(db, reset=True), embedder=HashEmbedder())
    results = pipe.run(frames)
    return pipe, results


@pytest.fixture(scope="session")
def index(day_run):
    return day_run[0].index


@pytest.fixture(scope="session")
def alerts(day_run):
    return [a for r in day_run[1] for a in r.alerts]
