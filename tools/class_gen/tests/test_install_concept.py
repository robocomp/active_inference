import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install_concept as ic  # noqa: E402

REAL = Path(__file__).resolve().parents[3]


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "toilet_concept" / "etc").mkdir(parents=True)
    shutil.copy(REAL / "toilet_concept/etc/config.toml", r / "toilet_concept/etc/config.toml")
    shutil.copy(REAL / "CONCEPT_AGENT_RECIPE.md", r / "CONCEPT_AGENT_RECIPE.md")
    (r / "common/concept_manifest").mkdir(parents=True)
    return r


@pytest.fixture
def staged(tmp_path, repo):
    s = tmp_path / "staging" / "sofa"
    (s / "etc").mkdir(parents=True)
    (s / "sofa.concept.toml").write_text('[concept]\nname = "sofa"\nagent_id = 32\n')
    cfg = (repo / "toilet_concept/etc/config.toml").read_text()
    cfg = cfg.replace("toilet_concept 31", "sofa_concept 32").replace("toilet_*", "sofa_*")
    cfg = cfg.replace("id = 31", "id = 32", 1)
    (s / "etc/config.toml").write_text(cfg)
    return s


def test_live_ids_are_skipped(repo, staged):
    assert ic.choose_id(repo, {32, 33}) == 34
    assert ic.choose_id(repo, set()) == 32


def test_install_layout(repo, staged):
    r = ic.install(staged, {32, 33}, repo)
    assert r["status"] == "ok" and r["agent_id"] == 34 and r["agent"] == "sofa_concept"
    link = repo / "sofa_concept/bin/sofa_concept"
    assert link.is_symlink() and str(link.readlink()) == "../../countable_concept/bin/countable_concept"
    cfg = (repo / "sofa_concept/etc/config.toml").read_text()
    assert "id = 34" in cfg and '"sofa_concept 34"' in cfg and "id = 32" not in cfg
    m = (repo / "common/concept_manifest/sofa.concept.toml").read_text()
    assert "agent_id = 34" in m
    assert "sofa_concept" in (repo / "CONCEPT_AGENT_RECIPE.md").read_text().split("Agent-ID registry")[1]


def test_install_refuses_existing(repo, staged):
    ic.install(staged, set(), repo)
    r = ic.install(staged, set(), repo)
    assert r["status"] == "failed" and "exists" in r["reason"]
    shutil.rmtree(repo / "sofa_concept")
    r = ic.install(staged, set(), repo)
    assert r["status"] == "failed" and "manifest" in r["reason"]
