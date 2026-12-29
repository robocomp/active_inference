import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import conclude_concept as cc  # noqa: E402
import install_concept as ic  # noqa: E402

REAL = Path(__file__).resolve().parents[3]
AGENTS_SH = "room_concept/estimation_scripts/scripts/concept_agents.sh"
LTOM = "ltom_agent/etc/config.toml"
RECIPE = "CONCEPT_AGENT_RECIPE.md"
SPREAD = '[shape]\nlayer_spread_m = [0.06, 0.06, 0.0, 0.1, 0.12, 0.0]\nlayer_spread_source = "s"\n'


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    for f in ("toilet_concept/etc/config.toml", RECIPE, AGENTS_SH, LTOM):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REAL / f, r / f)
    (r / "common/concept_manifest").mkdir(parents=True)
    return r


@pytest.fixture
def before(repo):
    return tree(repo)


@pytest.fixture
def run(tmp_path, repo, before):
    d = tmp_path / "20261228_100000_testtub"
    s = d / "staging" / "testtub"
    (s / "etc").mkdir(parents=True)
    (s / "testtub.concept.toml").write_text('[concept]\nname = "testtub"\nagent_id = 32\n' + SPREAD)
    cfg = (repo / "toilet_concept/etc/config.toml").read_text().replace("toilet", "testtub")
    (s / "etc/config.toml").write_text(cfg)
    r = ic.install(s, set(), repo, run_dir=d)
    assert r["status"] == "ok", r
    return d


def tree(r):
    return {str(p.relative_to(r)): (p.read_bytes() if p.is_file() else b"") for p in r.rglob("*") if p.is_file() or p.is_symlink()}


def rec(run):
    return json.loads((run / "trial.json").read_text())


def default_agents(repo):
    line = next(l for l in (repo / AGENTS_SH).read_text().splitlines() if l.startswith("CONCEPT_AGENTS="))
    return line.split('"')[1].split()


def test_install_records_the_trial(run):
    t = rec(run)
    assert t["state"] == "trial" and t["class"] == t["label"] == "testtub" and t["agent"] == "testtub_concept"
    assert set(t["files"]) == {"testtub_concept", "common/concept_manifest/testtub.concept.toml"} and t["agent_id"] > 32


def test_accept_joins_the_lists(repo, run, before):
    r = cc.conclude("accept", run, repo)
    assert r["status"] == "ok" and r["state"] == rec(run)["state"] == "permanent"
    assert default_agents(repo)[-1] == "testtub_concept" and default_agents(repo)[0] == "chair_concept"
    c = tomllib.loads((repo / LTOM).read_text())["LTOM"]
    assert c["classes"][-1] == "testtub" and c["recall_classes"][-1] == "testtub"
    subprocess.run(["bash", "-n", str(repo / AGENTS_SH)], check=True)
    for f, n in ((AGENTS_SH, 1), (LTOM, 2)):      # nothing else on any line changed
        a, b = before[f].decode().splitlines(), (repo / f).read_text().splitlines()
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == n


def test_concluded_twice_changes_nothing(repo, run):
    cc.conclude("accept", run, repo)
    t = tree(repo)
    for what in ("accept", "reject"):
        r = cc.conclude(what, run, repo)
        assert r["status"] == "failed" and "permanent" in r["reason"] and tree(repo) == t


def test_reject_moves_everything(repo, run, before):
    n = rec(run)["agent_id"]
    r = cc.conclude("reject", run, repo)
    assert r["status"] == "ok" and rec(run)["state"] == "rejected" and r["missing"] == []
    after = tree(repo)
    assert {k for k in after if after[k] != before.get(k)} == {RECIPE} and set(after) == set(before)
    assert (run / "rejected/testtub_concept/etc/config.toml").is_file()
    assert (run / "rejected/common/concept_manifest/testtub.concept.toml").is_file()
    recipe = after[RECIPE].decode()
    assert f"| {n} | retired (testtub, rejected " in recipe and "testtub_concept" not in recipe
    assert ic.next_free_agent_id(repo) == n + 1                    # retired, not reused


def test_reject_with_an_edited_and_a_missing_file(repo, run):
    (repo / "testtub_concept/etc/config.toml").write_text("edited")
    (repo / "common/concept_manifest/testtub.concept.toml").unlink()
    r = cc.conclude("reject", run, repo)
    assert r["status"] == "ok" and r["missing"] == ["common/concept_manifest/testtub.concept.toml"]
    assert (run / "rejected/testtub_concept/etc/config.toml").read_text() == "edited" and not (repo / "testtub_concept").exists()


@pytest.mark.parametrize("bad", ["../outside", "chair_concept", "/etc/hosts", "common/concept_manifest/chair.concept.toml"])
def test_reject_only_touches_its_own(repo, run, bad):
    t = rec(run)
    t["files"].append(bad)
    (run / "trial.json").write_text(json.dumps(t))
    before = tree(repo)
    r = cc.conclude("reject", run, repo)
    assert r["status"] == "failed" and bad in r["reason"] and tree(repo) == before and rec(run)["state"] == "trial"


def test_reject_refuses_a_live_agent(repo, run, tmp_path):
    exe = tmp_path / "testtub_concept"
    shutil.copy("/usr/bin/sleep", exe)
    p = subprocess.Popen([str(exe), "30"])
    try:
        time.sleep(0.2)
        before = tree(repo)
        r = cc.conclude("reject", run, repo)
        assert r["status"] == "failed" and "running" in r["reason"] and tree(repo) == before
    finally:
        p.terminate()
        p.wait()
    assert cc.conclude("reject", run, repo)["status"] == "ok"


def test_accept_needs_both_lists(repo, run):                      # half an accept is none
    (repo / LTOM).write_text("[LTOM]\nclasses = []\n")
    before = tree(repo)
    r = cc.conclude("accept", run, repo)
    assert r["status"] == "failed" and tree(repo) == before and rec(run)["state"] == "trial"


def test_main_prints_one_json_line(repo, run, capsys):
    assert cc.main(["reject", str(run), "--repo", str(repo)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and json.loads(out[0])["state"] == "rejected"
    assert cc.main(["reject", str(run / "nope"), "--repo", str(repo)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


# 2026-12-29: the disk was full. The new text could not be written, and undoing it rewrote the ORIGINAL in place, which emptied it.
def _full_disk(monkeypatch):
    def fail(self, *a, **k):
        open(self, "wb").close()   # as the kernel does it: the open truncates, the write finds no space
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Path, "write_text", fail)
    monkeypatch.setattr(Path, "write_bytes", fail)


def test_a_full_disk_leaves_every_file_as_it_was(repo, run, monkeypatch):
    was = {f: (repo / f).read_bytes() for f in (cc.AGENTS_SH, cc.LTOM)}
    with monkeypatch.context() as m:
        _full_disk(m)
        res = cc.conclude("accept", run, repo)
    assert res["status"] == "failed" and res["state"] == "trial" and "No space left" in res["reason"]
    assert {f: (repo / f).read_bytes() for f in was} == was
    assert not list(repo.rglob("*.new")) and not list(repo.rglob("*.old"))
    assert cc.conclude("accept", run, repo)["status"] == "ok"   # with space again, the same answer works


def test_a_failed_second_rename_puts_the_first_file_back(repo, run, monkeypatch):
    was = {f: (repo / f).read_bytes() for f in (cc.AGENTS_SH, cc.LTOM)}
    real = cc.os.replace

    def second_fails(src, dst):
        if str(src).endswith("config.toml.new"):
            _full_disk(monkeypatch)   # nothing can be written any more: the way back must not need space
            raise OSError(5, "Input/output error")
        real(src, dst)
    with monkeypatch.context() as m:
        m.setattr(cc.os, "replace", second_fails)
        res = cc.conclude("accept", run, repo)
    monkeypatch.undo()
    assert res["status"] == "failed"
    assert {f: (repo / f).read_bytes() for f in was} == was
    assert not list(repo.rglob("*.new")) and not list(repo.rglob("*.old"))
