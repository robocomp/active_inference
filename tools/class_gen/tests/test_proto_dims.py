import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proto_dims  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "PottedTree_cache_copy"  # faithful excerpt of the real cache file


def test_finds_by_content_not_filename(tmp_path):
    shutil.copy(FIX, tmp_path / "00b7c9510c40aed11f07740b64feb60551eec7d0")
    (tmp_path / "other").write_text("PROTO Monitor [ ]\n{ Box { size 9 9 9 } }\n")
    hits = proto_dims.find_by_content("PottedTree", tmp_path)
    assert [h.name for h in hits] == ["00b7c9510c40aed11f07740b64feb60551eec7d0"]


def test_pottedtree_reports_header_comment_dims():
    d = proto_dims.dims(FIX)  # the real PROTO has NO size field; 1.3 is only in the header comment
    assert 1.3 in d and d.count(0.3) == 2


def test_pottedtree_mesh_bbox_is_harvested():
    d = proto_dims.dims(FIX)
    assert len(d) == 3 + 3  # comment (3) + one bbox extent per axis (3)


def write(tmp_path, body, hdr="field SFFloat scale 1"):
    p = tmp_path / "x"
    p.write_text(f"PROTO Monitor [\n  {hdr}\n]\n{{\n{body}\n}}\n")
    return p


def test_template_expressions_default_scale(tmp_path):
    p = write(tmp_path, " size %<= fields.scale.value * 0.469 >% 0.2 %<= fields.scale.value * 0.01 >%")
    assert proto_dims.dims(p) == [0.469, 0.01, 0.2]


def test_non_unit_header_default_is_used(tmp_path):
    p = write(tmp_path, " size %<= fields.scale.value * 0.5 >% 1 1", hdr="field SFFloat scale 2")
    assert proto_dims.dims(p)[0] == pytest.approx(1.0)


def test_missing_default_fails_loudly(tmp_path):
    p = write(tmp_path, " size %<= fields.other.value * 0.5 >% 1 1")
    with pytest.raises(ValueError, match="other"):
        proto_dims.dims(p)


def test_power_operator_rejected(tmp_path):
    p = write(tmp_path, " size %<= 9 ** 9 ** 9 >% 1 1")
    with pytest.raises(ValueError):
        proto_dims.dims(p)
