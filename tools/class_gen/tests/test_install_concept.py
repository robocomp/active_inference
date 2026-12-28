import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install_concept as ic  # noqa: E402

SPREAD = '[shape]\nlayer_spread_m = [0.16, 0.16, 0.0, 0.304, 0.325, 0.0]\nlayer_spread_source = "15 products read"\n'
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
    (s / "sofa.concept.toml").write_text('[concept]\nname = "sofa"\nagent_id = 32\n' + SPREAD)
    cfg = (repo / "toilet_concept/etc/config.toml").read_text()
    cfg = cfg.replace("toilet_concept 31", "sofa_concept 32").replace("toilet_*", "sofa_*")
    cfg = cfg.replace("id = 31", "id = 32", 1)
    (s / "etc/config.toml").write_text(cfg)
    return s


def test_live_ids_are_skipped(repo, staged):
    free = ic.next_free_agent_id(repo)
    assert ic.choose_id(repo, set()) == free
    assert ic.choose_id(repo, {free, free + 1}) == free + 2


def test_install_layout(repo, staged):
    n = ic.next_free_agent_id(repo) + 2
    r = ic.install(staged, {n - 2, n - 1}, repo)
    assert r["status"] == "ok" and r["agent_id"] == n and r["agent"] == "sofa_concept"
    link = repo / "sofa_concept/bin/sofa_concept"
    assert link.is_symlink() and str(link.readlink()) == "../../countable_concept/bin/countable_concept"
    cfg = (repo / "sofa_concept/etc/config.toml").read_text()
    assert f"id = {n}" in cfg and f'"sofa_concept {n}"' in cfg and "id = 32" not in cfg
    m = (repo / "common/concept_manifest/sofa.concept.toml").read_text()
    assert f"agent_id = {n}" in m
    assert "sofa_concept" in (repo / "CONCEPT_AGENT_RECIPE.md").read_text().split("Agent-ID registry")[1]
    before = (REAL / "CONCEPT_AGENT_RECIPE.md").read_text().split("Agent-ID registry")[0]
    after = (repo / "CONCEPT_AGENT_RECIPE.md").read_text()
    assert after.startswith(before) and len(after) > len((REAL / "CONCEPT_AGENT_RECIPE.md").read_text())   # nothing above the registry lost


def test_install_refuses_existing(repo, staged):
    ic.install(staged, set(), repo)
    r = ic.install(staged, set(), repo)
    assert r["status"] == "failed" and "exists" in r["reason"]
    shutil.rmtree(repo / "sofa_concept")
    r = ic.install(staged, set(), repo)
    assert r["status"] == "failed" and "manifest" in r["reason"]


def test_failure_after_first_write_rolls_back(repo, staged, monkeypatch):
    before = (repo / "CONCEPT_AGENT_RECIPE.md").read_bytes()

    def boom(repo_, cls, agent_id):
        (repo_ / "CONCEPT_AGENT_RECIPE.md").write_text("half written")
        raise RuntimeError("disk full")
    monkeypatch.setattr(ic, "_register", boom)
    r = ic.install(staged, set(), repo)
    assert r["status"] == "failed" and "disk full" in r["reason"] and r["agent"] == "sofa_concept"
    assert not (repo / "sofa_concept").exists()
    assert not (repo / "common/concept_manifest/sofa.concept.toml").exists()
    assert (repo / "CONCEPT_AGENT_RECIPE.md").read_bytes() == before
    monkeypatch.undo()
    assert ic.install(staged, set(), repo)["status"] == "ok"      # a retry is not blocked by leftovers


def test_failed_main_prints_the_json_line(repo, staged, monkeypatch, capsys):
    monkeypatch.setattr(ic, "_register", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    assert ic.main([str(staged), "--repo", str(repo)]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and json.loads(out[0])["status"] == "failed"

@pytest.mark.parametrize("shape, why", [
    ("", "layer_spread_m"),                                                                # none: the shape latent would be zero
    ("[shape]\nlayer_spread_m = [0.1, 0.1, 0.0, 0.2, 0.2, 0.0]\n", "layer_spread_source"),  # unsourced
    ("[shape]\nlayer_spread_m = [0.1, 0.2]\nlayer_spread_source = \"x\"\n", "6"),           # wrong length
    ("[shape]\nlayer_spread_m = [0.1, 0.1, 0.0, -0.2, 0.2, 0.0]\nlayer_spread_source = \"x\"\n", "non-negative"),
    ("[shape]\nlayer_spread_m = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\nlayer_spread_source = \"x\"\n", "zero"),
])
def test_install_refuses_a_card_without_its_layer_spread(repo, staged, shape, why):
    """12-20: the generated sofa card had none, so the engine took a box for an exact sofa (sigma floor 1.65 cm, errors 10-90 cm)."""
    (staged / "sofa.concept.toml").write_text('[concept]\nname = "sofa"\nagent_id = 32\n' + shape)
    r = ic.install(staged, set(), repo)
    assert r["status"] == "failed" and why in r["reason"]
    assert not (repo / "sofa_concept").exists() and not (repo / "common/concept_manifest/sofa.concept.toml").exists()


@pytest.mark.parametrize("n, shape", [(1, "box"), (3, "parts")])
def test_the_trial_says_whether_the_card_is_one_box(repo, staged, tmp_path, n, shape):
    """The second question states it, also after a restart."""
    with open(staged / "sofa.concept.toml", "a") as f:
        f.write('[[shape.part]]\nname = "p"\n' * n)
    assert ic.install(staged, set(), repo, tmp_path)["status"] == "ok"
    assert json.loads((tmp_path / "trial.json").read_text())["shape"] == shape


@pytest.mark.parametrize("report, ratio", [('{"error_ratio": "1.36"}', "1.36"), (None, "")])
def test_the_trial_keeps_the_synthetic_error_ratio(repo, staged, tmp_path, report, ratio):
    if report:
        (staged / "fit_gate.json").write_text(report)
    assert ic.install(staged, set(), repo, tmp_path)["status"] == "ok"
    assert json.loads((tmp_path / "trial.json").read_text())["error_ratio"] == ratio


@pytest.mark.parametrize("report, note", [('{"size_note": "too high"}', "too high"), (None, "")])
def test_the_trial_keeps_the_reviewers_size_doubt(repo, staged, tmp_path, report, note):
    if report:
        (staged / "review_note.json").write_text(report)
    assert ic.install(staged, set(), repo, tmp_path)["status"] == "ok"
    assert json.loads((tmp_path / "trial.json").read_text())["size_note"] == note
