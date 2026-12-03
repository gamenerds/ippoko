"""Local model disk sizes and cache deletion, on a fake Hugging Face cache, and the app messages that use them."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants as hf_constants

from helpers import make_host, wait_for
from ippoko.config import IppokoConfig
from ippoko.daemon import DaemonState
from ippoko.models import LOCAL_CATALOG, LocalModelChoice, delete_local_model_cache, local_model_disk_sizes

ACTIVE, PLAIN, SHARED, PARTIAL, TWIN, MISSING = LOCAL_CATALOG
COMMIT = "a" * 40


def _repo(hub: Path, choice: LocalModelChoice) -> Path:
    return hub / f"models--{choice.repo.replace('/', '--')}"


def _add_file(hub: Path, choice: LocalModelChoice, name: str, size: int, *, shared: str = "") -> None:
    """A finished download, as huggingface_hub lays it out; `shared` (a hex digit) puts the bytes in the cache-wide store."""
    repo = _repo(hub, choice)
    snapshot, blob = repo / "snapshots" / COMMIT, repo / "blobs" / f"etag-{name}"
    snapshot.mkdir(parents=True, exist_ok=True)
    blob.parent.mkdir(exist_ok=True)
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text(COMMIT)
    if shared:
        digest = shared * 64
        store = hub / "blobs" / digest[:2] / digest
        store.parent.mkdir(parents=True, exist_ok=True)
        (hub / "blobs" / ".huggingface-shared-blobs").write_text("1\n")
        store.write_bytes(b"w" * size)
        with store.with_name(f"{digest}.refs").open("a") as refs:
            refs.write(f"{blob.relative_to(hub).as_posix()}\n")
        blob.symlink_to(Path("../../blobs") / digest[:2] / digest)
    else:
        blob.write_bytes(b"w" * size)
    (snapshot / name).symlink_to(Path("../../blobs") / blob.name)


@pytest.fixture()
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "hub").resolve()
    root.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(root))
    _add_file(root, ACTIVE, "model.safetensors", 5000)
    _add_file(root, PLAIN, "model.safetensors", 3000)
    _add_file(root, PLAIN, "config.json", 20)
    _add_file(root, SHARED, "model.safetensors", 7000, shared="b")
    _add_file(root, SHARED, "tokenizer.json", 400, shared="c")
    _add_file(root, TWIN, "tokenizer.json", 400, shared="c")
    partial = _repo(root, PARTIAL) / "blobs"
    partial.mkdir(parents=True)
    (partial / "etag.incomplete").write_bytes(b"w" * 900)
    return root


def test_disk_sizes_cover_shared_partial_and_missing_models(hub: Path, tmp_path: Path) -> None:
    assert local_model_disk_sizes(LOCAL_CATALOG) == {
        ACTIVE.id: 5000 + 40, PLAIN.id: 3020 + 40, SHARED.id: 7400 + 40, PARTIAL.id: 900, TWIN.id: 400 + 40, MISSING.id: 0,
    }  # 40: refs/main
    assert set(local_model_disk_sizes(LOCAL_CATALOG, tmp_path / "no-such-cache").values()) == {0}


def test_sizes_ignore_links_that_leave_the_cache(hub: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x" * 9999)
    (_repo(hub, PLAIN) / "blobs" / "evil").symlink_to(outside)
    (_repo(hub, PLAIN) / "blobs" / "dangling").symlink_to(tmp_path / "gone")
    assert local_model_disk_sizes(LOCAL_CATALOG)[PLAIN.id] == 3060
    delete_local_model_cache(PLAIN)
    assert outside.exists() and not _repo(hub, PLAIN).exists()


def test_delete_frees_the_weights_even_from_the_shared_store(hub: Path) -> None:
    """huggingface_hub 2.x keeps weights in `hub/blobs`; removing only the repo folder would free a few KB of links."""
    assert delete_local_model_cache(SHARED) == 7000 + 40
    assert not _repo(hub, SHARED).exists()
    sizes = local_model_disk_sizes(LOCAL_CATALOG)
    assert sizes[SHARED.id] == 0 and sizes[TWIN.id] == 440, "a file another model uses stays"
    assert not (hub / "blobs" / "bb" / ("b" * 64)).exists() and (hub / "blobs" / "cc" / ("c" * 64)).exists()
    assert delete_local_model_cache(TWIN) == 440, "its last user frees it"


def test_delete_handles_partial_missing_and_suspicious_repos(hub: Path, tmp_path: Path) -> None:
    assert delete_local_model_cache(PARTIAL) == 900 and not _repo(hub, PARTIAL).exists()
    assert delete_local_model_cache(MISSING) == 0
    assert delete_local_model_cache(PLAIN, cache_dir=tmp_path / "no-such-cache") == 0

    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "keep.txt").write_text("keep")
    _repo(hub, MISSING).symlink_to(precious)
    assert delete_local_model_cache(MISSING) == 0
    assert (precious / "keep.txt").exists(), "a repo folder that links elsewhere is not followed"


def _catalogs(host) -> list[dict[str, int]]:  # noqa: ANN001
    sent = [c.args[0] for c in host.bridge.send.call_args_list]
    return [{m["id"]: m["size_bytes"] for m in p["local_models"]} for p in sent if p["type"] == "model_catalog"]


def _host(tmp_path: Path):  # noqa: ANN202
    cfg = IppokoConfig(root_dir=tmp_path)
    assert cfg.local_llm.model == ACTIVE.id
    return make_host(cfg, MagicMock())


def test_app_refreshes_and_deletes_models(hub: Path, tmp_path: Path) -> None:
    host = _host(tmp_path)
    host._on_message({"type": "refresh_local_models"})
    assert wait_for(lambda: len(_catalogs(host)) == 1)
    assert _catalogs(host)[0][SHARED.id] == 7440

    host._on_message({"type": "delete_local_model", "id": SHARED.id})
    assert wait_for(lambda: len(_catalogs(host)) == 2)
    assert _catalogs(host)[1][SHARED.id] == 0 and _catalogs(host)[1][PLAIN.id] == 3060

    host._on_message({"type": "delete_local_model", "id": ACTIVE.id})
    assert wait_for(lambda: len(_catalogs(host)) == 3)
    assert _catalogs(host)[2][ACTIVE.id] == 5040 and _repo(hub, ACTIVE).is_dir(), "the model in use is never deleted"

    host._on_message({"type": "delete_local_model", "id": "../../etc"})
    host._on_message({"type": "delete_local_model"})
    assert not wait_for(lambda: len(_catalogs(host)) > 3, seconds=0.1)


def test_catalog_is_resent_once_a_download_ends(hub: Path, tmp_path: Path) -> None:
    host = _host(tmp_path)
    host._on_state(DaemonState.DOWNLOADING, "Downloading...")
    host._on_state(DaemonState.DOWNLOADING, "Still downloading...")
    assert not wait_for(lambda: _catalogs(host), seconds=0.1)
    host._on_state(DaemonState.STARTING, "Warming up...")
    assert wait_for(lambda: len(_catalogs(host)) == 1)
    host._on_state(DaemonState.IDLE, "")
    assert not wait_for(lambda: len(_catalogs(host)) > 1, seconds=0.1)
