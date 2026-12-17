"""Self-check: the replayed beliefs must equal the live track log, exactly, on the rows both took a measurement.

Replay CSV: Task 1's (tracker_replay --csv). Live CSV: the agent's track log (common/track_log/track_log.h), which writes
every float with std::format "{:.6g}". "Exactly" therefore means: the replay's float32 value, printed with the same 6 significant
digits, is the live value. Both sides are compared in that printed space and max_abs_diff is the largest |difference| there
(0 when every row matches). The sd_* columns are rebuilt the way log_track_row does:
sd_k = sqrt(max(0f, float(S(k,k)))) in float32 for k = cx, cy, H, w, h -> sd_x, sd_y, sd_h, sd_w, sd_d, and
sd_yaw = sqrt(max(0f, var_yaw_marg)) (the marginal yaw variance, NOT the c55 diagonal).

Join: (node, capture_ms), measured == 1 on both sides. Replay rows with replayed == 0 (recorded fallback, no belief) are not
compared; they are counted in n_fallback, and the live rows sharing their key are not "unmatched". A class whose rows are all
fallback (Rests_on / support-bank path writes no dump) is `not_replayable` in stage 1: ok is False and the flag says why.
"""
import csv
import math
from dataclasses import dataclass, field

import numpy as np

STATE = ("cx", "cy", "h", "w", "d", "yaw")
SD = ("sd_x", "sd_y", "sd_yaw", "sd_w", "sd_d", "sd_h")
COLUMNS = STATE + SD
# sd column -> index of the cov diagonal entry, state order (cx, cy, H, w, h, yaw) = (cx, cy, h, w, d, yaw)
_SD_DIAG = {"sd_x": 0, "sd_y": 1, "sd_h": 2, "sd_w": 3, "sd_d": 4}


@dataclass
class SelfCheck:
    n_rows: int = 0          # replay rows compared (measured, replayed)
    n_live: int = 0          # live measured rows expected to be matched (those not sharing a key with a fallback row)
    n_matched: int = 0
    n_fallback: int = 0      # replay measured rows with replayed == 0, excluded and counted
    n_duplicate_keys: int = 0
    not_replayable: bool = False
    max_abs_diff: dict = field(default_factory=dict)
    ok: bool = False


def _g(x: float) -> float:
    """What a float32 prints as under {:.6g}, read back."""
    return float(format(float(np.float32(x)), ".6g"))


def _sd(v: float) -> float:
    x = np.float32(v)
    # C++ std::max(0.0f, x) is (0 < x ? x : 0): a NaN diagonal gives 0, not NaN (np.maximum would propagate it)
    return float(np.sqrt(x if np.float32(0.0) < x else np.float32(0.0)))


def _replay_values(r: dict) -> dict:
    out = {c: _g(float(r[c])) for c in STATE}
    for k, i in _SD_DIAG.items():
        out[k] = _g(_sd(float(r[f"c{i}{i}"])))
    out["sd_yaw"] = _g(_sd(float(r["var_yaw_marg"])))
    return out


def _load_replay(path):
    rows, fallback = {}, set()
    dup = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["measured"]) != 1:
                continue
            key = (r["node"], int(r["capture_ms"]))
            if int(r["replayed"]) != 1:
                fallback.add(key)
                continue
            if key in rows:
                dup += 1
            rows[key] = _replay_values(r)
    return rows, fallback, dup


def _load_live(path):
    rows, dup = {}, 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["measured"]) != 1:
                continue
            key = (r["node"], int(r["capture_ms"]))
            if key in rows:
                dup += 1
            rows[key] = {c: float(r[c]) for c in COLUMNS}
    return rows, dup


def compare(replay_csv: str, live_csv: str) -> SelfCheck:
    rep, fallback, d1 = _load_replay(replay_csv)
    live, d2 = _load_live(live_csv)
    res = SelfCheck(n_rows=len(rep), n_fallback=len(fallback), n_duplicate_keys=d1 + d2)
    res.max_abs_diff = dict.fromkeys(COLUMNS, 0.0)
    expected_live = {k for k in live if k not in fallback}
    res.n_live = len(expected_live)
    for key, rv in rep.items():
        lv = live.get(key)
        if lv is None:
            continue
        res.n_matched += 1
        for c in COLUMNS:
            a, b = rv[c], lv[c]
            d = 0.0 if (a == b or (math.isnan(a) and math.isnan(b))) else abs(a - b)
            if math.isnan(d):
                d = math.inf
            res.max_abs_diff[c] = max(res.max_abs_diff[c], d)
    res.not_replayable = res.n_rows == 0 and res.n_fallback > 0
    res.ok = (not res.not_replayable and res.n_rows > 0 and res.n_matched == res.n_rows == res.n_live
              and res.n_duplicate_keys == 0 and all(v == 0 for v in res.max_abs_diff.values()))
    return res
