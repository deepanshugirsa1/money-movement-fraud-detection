import json

import pytest

from mmfd import features, silver
from mmfd.config import load
from mmfd.generate import generate
from mmfd.spark import session


@pytest.fixture(scope="session")
def cfg():
    return load()


@pytest.fixture(scope="session")
def spark():
    s = session("tests")
    yield s
    s.stop()


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory, cfg):
    d = tmp_path_factory.mktemp("raw")
    generate(3000, 7, d, cfg)
    return d


@pytest.fixture(scope="session")
def raw(spark, raw_dir):
    return silver.read_raw(spark, raw_dir)


@pytest.fixture(scope="session")
def summary(raw_dir):
    return json.loads((raw_dir / "summary.json").read_text())


@pytest.fixture(scope="session")
def feats(raw):
    clean, _, _ = silver.clean_transfers(raw["transfers"])
    return features.build(clean, raw["logins"], raw["accounts"], raw["bank_links"], raw["fraud_labels"]).cache()
