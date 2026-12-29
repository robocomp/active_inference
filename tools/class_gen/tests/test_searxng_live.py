import os
import pytest

SEARX_URL = "http://127.0.0.1:8888"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("CLASS_GEN_LIVE") != "1", reason="set CLASS_GEN_LIVE=1"),
]


def test_json_results():
    import requests
    r = requests.get(f"{SEARX_URL}/search",
                     params={"q": "3-seat sofa dimensions", "format": "json"}, timeout=30)
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) >= 5
    assert all("url" in x for x in results)
