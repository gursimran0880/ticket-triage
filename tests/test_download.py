import hashlib

import pytest

from scripts.download import FILES, fetch


def test_keeps_good_files_replaces_bad_ones_and_rejects_damage(tmp_path):
    source, target = tmp_path / "source", tmp_path / "folder" / "file"
    source.write_bytes(b"published")
    good = hashlib.sha256(b"published").hexdigest()
    assert fetch(source.as_uri(), target, good) is True
    assert fetch("file:///not/there", target, good) is False  # no request for an intact file
    target.write_bytes(b"half a fi")
    assert fetch(source.as_uri(), target, good) is True
    assert target.read_bytes() == b"published"

    source.write_bytes(b"tampered")
    target.unlink()
    with pytest.raises(SystemExit):
        fetch(source.as_uri(), target, good)
    assert list(target.parent.iterdir()) == []


def test_every_download_is_pinned_to_a_version():
    assert all("/resolve/main/" not in url and len(digest) == 64 for url, _, digest in FILES)
