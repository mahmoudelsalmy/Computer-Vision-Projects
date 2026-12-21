"""The community-photograph download is opt-in and says why."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FETCH = PROJECT_ROOT / "evaluation" / "fetch_real_photos.py"


def load_module():
    spec = importlib.util.spec_from_file_location("fetch_real_photos", FETCH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("fetch_real_photos", module)
    spec.loader.exec_module(module)
    return module


fetch_real_photos = load_module()


def test_refuses_without_explicit_opt_in(tmp_path, monkeypatch, capsys):
    # No network: the script has to stop before it opens a connection.
    def explode(*args, **kwargs):
        raise AssertionError("the script tried to download without an opt-in")

    monkeypatch.setattr(fetch_real_photos.urllib.request, "urlopen", explode)
    monkeypatch.setattr(sys, "argv", ["fetch_real_photos.py", "--out-dir", str(tmp_path)])

    exit_code = fetch_real_photos.main()

    assert exit_code == 1
    message = capsys.readouterr().err
    assert "--accept-identifier-risk" in message
    assert not any(tmp_path.iterdir())


def test_opt_in_flag_is_documented():
    doc = fetch_real_photos.__doc__ or ""
    assert "--accept-identifier-risk" in doc
    assert "student" in doc.lower()
