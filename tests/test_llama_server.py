"""Local model catalog, the managed llama-server backend, and live switching between local models."""

from __future__ import annotations

import base64
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants as hf_constants

import ippoko.daemon as daemon_mod
import ippoko.llama_server as llama_mod
import ippoko.local_llm as local_llm_mod
import ippoko.models as models_mod
from helpers import make_daemon, make_host, wait_for
from ippoko.cancel import TurnCancelled, cancellable
from ippoko.config import IppokoConfig, load_config, on_setting_change, sync_from_disk
from ippoko.daemon import DaemonState
from ippoko.llama_server import LlamaServerBackend, build_command, prepare_chat_template
from ippoko.local_hub import LocalVoiceHub
from ippoko.local_llm import LocalBrain
from ippoko.memory import MemoryStore
from ippoko.models import (
    LOCAL_CATALOG,
    LocalModelChoice,
    current_local_model,
    find_local_model,
    resolve_local_model,
    set_local_model,
)
from ippoko.registry import ThreadRegistry

QWEN4, QWEN8, MISTRAL24, LLAMA8, QWEN14, QWEN30 = (c.id for c in LOCAL_CATALOG)
GGUF_CHOICE = LocalModelChoice(
    id="example/test-gguf:2.6bpw",
    label="Test GGUF",
    engine="llama_cpp",
    repo="example/test-gguf",
    gguf_file="model-2.6bpw.gguf",
    mmproj_file="mmproj.gguf",
    draft_file="draft.gguf",
    spec_type="draft-dspark",
    reasoning_effort="none",
)
INKLING = GGUF_CHOICE.id


def test_local_catalog_lookup_resolve_and_persist(tmp_path: Path) -> None:
    assert [c.engine for c in LOCAL_CATALOG] == ["mlx"] * 6
    assert [c.vision for c in LOCAL_CATALOG] == [True, True, True, False, False, False]
    assert find_local_model(MISTRAL24).repo == MISTRAL24
    assert find_local_model("someone/else") is None

    assert resolve_local_model("mistral").id == MISTRAL24
    assert resolve_local_model("llama").id == LLAMA8
    assert resolve_local_model("qwen 14b").id == QWEN14
    assert resolve_local_model("qwen 30b").id == QWEN30
    assert resolve_local_model("Qwen 8B").id == QWEN8
    assert resolve_local_model("4b").id == QWEN4
    assert resolve_local_model("qwen") is None, "ambiguous across Qwen sizes"
    assert resolve_local_model("nonsense") is None

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[local_llm]\nmodel = "{QWEN4}"\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert current_local_model(cfg).id == QWEN4
    assert set_local_model(cfg, find_local_model(MISTRAL24)) is True
    assert set_local_model(cfg, find_local_model(MISTRAL24)) is False
    assert current_local_model(load_config(str(cfg_path))).id == MISTRAL24, "survives a restart"

    cfg.local_llm.model = "my-org/custom-mlx"
    custom = current_local_model(cfg)
    assert (custom.id, custom.engine, custom.repo) == ("my-org/custom-mlx", "mlx", "my-org/custom-mlx")


def test_llama_server_command_line_for_inkling(tmp_path: Path) -> None:
    cmd = build_command(
        "/bin/llama-server", GGUF_CHOICE, model="/w/m.gguf", mmproj="/w/mm.gguf", draft="/w/d.gguf",
        port=8431, ctx_size=8192, chat_template_file="/tmp/no_think.jinja",
    )
    flag = lambda name: cmd[cmd.index(name) + 1]  # noqa: E731
    assert flag("--model") == "/w/m.gguf" and flag("--mmproj") == "/w/mm.gguf"
    assert flag("--model-draft") == "/w/d.gguf" and flag("--spec-type") == "draft-dspark"
    assert flag("--spec-draft-n-max") == "3" and flag("--n-gpu-layers-draft") == "99"
    assert flag("--chat-template-file") == "/tmp/no_think.jinja"
    assert json.loads(flag("--chat-template-kwargs")) == {"reasoning_effort": "none"}
    assert flag("--host") == "127.0.0.1" and flag("--port") == "8431" and flag("--ctx-size") == "8192"
    assert flag("--parallel") == "2", "one slot for the Voice Hub, one for the short classifiers"
    assert "--jinja" in cmd

    plain = build_command("/bin/llama-server", find_local_model(QWEN4), model="/w/m.gguf", mmproj="", draft="",
                          port=9000, ctx_size=4096)
    assert not {"--mmproj", "--model-draft", "--spec-type", "--chat-template-file", "--chat-template-kwargs"} & set(plain)

    import struct
    tmpl = b"{%- set x = '<|message_model|><|content_text|>' -%}"
    fake_gguf = tmp_path / "inkling.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"tokenizer.chat_template" + struct.pack("<IQ", 8, len(tmpl)) + tmpl)
    out = prepare_chat_template(str(fake_gguf), out_dir=tmp_path, reasoning_effort="none")
    assert out and '<|message_model|><|content_text|>' in Path(out).read_text(encoding="utf-8")
    assert 'reasoning_effort in ("none", 0, 0.0)' in Path(out).read_text(encoding="utf-8")
    assert prepare_chat_template(str(fake_gguf), out_dir=tmp_path, reasoning_effort="high") == ""


class _ChatHandler(BaseHTTPRequestHandler):
    bodies: list[dict] = []
    content: str | None = "hello"

    def do_POST(self) -> None:  # noqa: N802
        self.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": self.content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *_args) -> None:
        pass


@pytest.fixture()
def chat_server():
    _ChatHandler.bodies, _ChatHandler.content = [], "hello"
    server = HTTPServer(("127.0.0.1", 0), _ChatHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def test_chat_request_payload_images_and_empty_content(chat_server, tmp_path: Path) -> None:
    backend = LlamaServerBackend(IppokoConfig(root_dir=tmp_path), GGUF_CHOICE)
    backend.port = chat_server.server_address[1]
    backend._proc = MagicMock(poll=MagicMock(return_value=None))
    shot = tmp_path / "screen.jpg"
    shot.write_bytes(b"\xff\xd8fakejpeg")

    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "what is on screen?"}]
    assert backend.chat(msgs, max_tokens=50, temperature=0.45, repetition_penalty=1.15, json_object=True,
                        images=[str(shot)]) == "hello"
    body = _ChatHandler.bodies[-1]
    assert body["repeat_penalty"] == 1.15 and body["repeat_last_n"] == 512 and body["cache_prompt"] is True
    assert body["presence_penalty"] == 0.25 and body["dry_multiplier"] == 0.25
    assert body["max_tokens"] == 50 and body["temperature"] == 0.45
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"reasoning_effort": "none"}

    backend.chat(msgs, reasoning_effort="minimal")
    assert _ChatHandler.bodies[-1]["reasoning_effort"] == "minimal"
    assert _ChatHandler.bodies[-1]["chat_template_kwargs"] == {"reasoning_effort": "minimal"}
    image, text = body["messages"][1]["content"]
    assert image["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(shot.read_bytes()).decode()
    assert text == {"type": "text", "text": "what is on screen?"}
    assert msgs[1]["content"] == "what is on screen?", "caller's messages are not mutated"

    _ChatHandler.content = None
    assert backend.chat(msgs) == ""
    body = _ChatHandler.bodies[-1]
    assert not {"repeat_penalty", "response_format", "id_slot"} & set(body)
    assert body["messages"] == msgs
    for slot in (0, 1):
        backend.chat(msgs, slot=slot)
        assert _ChatHandler.bodies[-1]["id_slot"] == slot


FAKE_SERVER = """#!{python}
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
if {fail}:
    print("error: model is corrupt", flush=True)
    sys.exit(3)
port = int(args[args.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        marker = os.environ.get("FAKE_DIE_ONCE", "")
        if marker and not os.path.exists(marker):
            open(marker, "w").close()
            os._exit(1)
        out = json.dumps({{"choices": [{{"message": {{"content": "pong"}}}}]}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass
print("fake llama-server listening", flush=True)
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _fake_server_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> IppokoConfig:
    binary = tmp_path / "llama-server"
    binary.write_text(FAKE_SERVER.format(python=sys.executable, fail=fail), encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setattr(llama_mod, "resolve_weight", lambda repo, filename, **_kw: str(tmp_path / filename))
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.logs_dir.mkdir(parents=True)
    cfg.local_llm.llama_server_path = str(binary)
    return cfg


def test_backend_starts_restarts_once_and_stops_idempotently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _fake_server_config(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_DIE_ONCE", str(tmp_path / "died"))
    backend = LlamaServerBackend(cfg, GGUF_CHOICE)
    backend.start()
    try:
        crashed_pid = backend._proc.pid
        assert backend.chat([{"role": "user", "content": "ping"}]) == "pong", "retries once after a mid-request crash"
        assert backend.running and backend._proc.pid != crashed_pid
        assert "fake llama-server listening" in (cfg.logs_dir / "llama-server.log").read_text(encoding="utf-8")

        first_pid = backend._proc.pid
        os.kill(first_pid, signal.SIGKILL)
        backend._proc.wait()
        assert backend.chat([{"role": "user", "content": "ping"}]) == "pong", "restarts after an unexpected death"
        assert backend._proc.pid != first_pid
    finally:
        proc = backend._proc
        backend.stop()
        backend.stop()
    assert proc.poll() is not None and not backend.running


def test_backend_reports_early_exit_with_log_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = LlamaServerBackend(_fake_server_config(tmp_path, monkeypatch, fail=True), GGUF_CHOICE)
    with pytest.raises(RuntimeError, match="model is corrupt"):
        backend.start()
    assert not backend.running


def test_missing_llama_server_is_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    monkeypatch.setattr(llama_mod.Path, "is_file", lambda self: False)
    with pytest.raises(RuntimeError, match="llama-server not found"):
        llama_mod.find_llama_server(cfg)


class FakeBackend:
    def __init__(self, events: list[str], brain_ref: list[LocalBrain]) -> None:
        self.events, self.brain_ref = events, brain_ref
        self.calls: list[dict] = []

    def __call__(self, config: IppokoConfig, choice) -> FakeBackend:  # noqa: ANN001
        self.choice = choice
        return self

    def start(self, **_kw) -> None:
        self.events.append(f"start {self.choice.id} (mlx freed={self.brain_ref[0]._model is None})")

    def stop(self) -> None:
        self.events.append(f"stop {self.choice.id}")

    def chat(self, messages, **kwargs) -> str:  # noqa: ANN001
        self.calls.append({"messages": messages, **kwargs})
        return "SEND" if len(self.calls) > 1 else "OK"


@pytest.fixture()
def switchable_brain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import ippoko.models as models_mod

    monkeypatch.setattr(models_mod, "LOCAL_CATALOG", (*LOCAL_CATALOG, GGUF_CHOICE))
    cfg = IppokoConfig(root_dir=tmp_path)
    events: list[str] = []
    brain = LocalBrain(cfg)
    backend = FakeBackend(events, [brain])
    monkeypatch.setattr(local_llm_mod, "LlamaServerBackend", backend)

    def fake_mlx_load(repo: str, **_kw) -> tuple[object, object, MagicMock]:
        if repo == QWEN4:
            raise RuntimeError("utility model missing")  # so the chat model covers for it; test_utility_worker.py has both
        events.append(f"load {repo} (llama stopped={brain._llama is None})")
        return object(), object(), MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))

    import mlx_vlm

    monkeypatch.setattr(brain, "_load_mlx", fake_mlx_load)
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: MagicMock(text="OK"))
    return cfg, brain, backend, events


def test_local_brain_routes_llama_cpp_through_the_server(switchable_brain, tmp_path: Path) -> None:
    cfg, brain, backend, events = switchable_brain
    cfg.local_llm.model = INKLING
    assert brain.warmup() is True
    assert events == [f"start {INKLING} (mlx freed=True)"]
    assert backend.calls[0]["max_tokens"] == 2, "warmup ping"

    brain.chat([{"role": "user", "content": "hi"}], temperature=0.45, repetition_penalty=1.15, json_object=True)
    assert backend.calls[-1]["repetition_penalty"] == 1.15 and backend.calls[-1]["json_object"] is True
    assert brain.classify_setting("Reply with one word.", "hello") == "SEND"

    shot = tmp_path / "s.png"
    shot.write_bytes(b"png")
    brain.read_screen(shot)
    assert backend.calls[-1]["images"] == [str(shot)]

    brain.close()
    assert events[-1] == f"stop {INKLING}" and brain.warmup() is True, "close then warmup brings it back"


def test_short_classifiers_stay_off_the_voice_hub_slot(switchable_brain, tmp_path: Path) -> None:
    cfg, brain, backend, _events = switchable_brain
    cfg.local_llm.model = INKLING
    assert brain.warmup() is True
    shot = tmp_path / "s.png"
    shot.write_bytes(b"png")
    brain.classify_setting("Reply with one word.", "hello")
    brain.evaluate_turn("What's on my schedule today?", assistant_name="Mika", in_session=True)
    brain.read_screen(shot)
    assert [c["slot"] for c in backend.calls[1:]] == [1, 1, 1]  # after the warmup ping

    hub = LocalVoiceHub(cfg, MemoryStore(cfg), ThreadRegistry(cfg), brain)
    backend.calls.clear()
    assert hub.prewarm() is True
    hub.send("hey")  # "SEND" is not JSON, so this also runs the repair pass
    assert [c["slot"] for c in backend.calls] == [0, 1, 0, 1], "prewarm, tool plan, reply, repair"


def test_turn_gate_runs_while_the_hub_slot_is_busy_and_reload_waits_for_both(
    switchable_brain, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, brain, backend, events = switchable_brain
    cfg.local_llm.model = INKLING
    assert brain.warmup() is True
    hub_started, release_hub = threading.Event(), threading.Event()

    def chat(messages, *, slot=None, **_kw) -> str:  # noqa: ANN001
        if slot == 0:
            hub_started.set()
            assert release_hub.wait(5)
            events.append("hub reply")
        return "SEND"

    monkeypatch.setattr(backend, "chat", chat)
    hub_call = threading.Thread(target=brain.chat, args=([{"role": "user", "content": "hi"}],), kwargs={"slot": 0})
    hub_call.start()
    assert hub_started.wait(5)
    gate: list[str] = []
    gate_call = threading.Thread(target=lambda: gate.append(brain.classify_setting("Reply with one word.", "hello")), daemon=True)
    gate_call.start()
    gate_call.join(5)
    assert gate == ["SEND"], "slot 1 answers while slot 0 is still generating"

    closing = threading.Thread(target=brain.close)
    closing.start()
    closing.join(0.1)
    assert closing.is_alive(), "the server is not stopped under a running request"
    release_hub.set()
    closing.join(5)
    hub_call.join(5)
    assert events[-2:] == ["hub reply", f"stop {INKLING}"]


def test_reload_frees_the_old_model_before_loading_the_new_one(switchable_brain) -> None:
    cfg, brain, _backend, events = switchable_brain
    cfg.local_llm.model = MISTRAL24
    assert brain.warmup() is True
    cfg.local_llm.model = INKLING
    assert brain.reload() is True
    cfg.local_llm.model = QWEN8
    assert brain.reload() is True
    assert events == [
        f"load {MISTRAL24} (llama stopped=True)",
        f"start {INKLING} (mlx freed=True)",
        f"stop {INKLING}",
        f"load {QWEN8} (llama stopped=True)",
    ]


def test_reload_clears_a_previous_load_failure(switchable_brain, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, brain, backend, _events = switchable_brain
    cfg.local_llm.model = INKLING
    monkeypatch.setattr(backend, "start", MagicMock(side_effect=RuntimeError("no binary")))
    assert brain.warmup() is False and brain.warmup() is False
    cfg.local_llm.model = QWEN8
    assert brain.reload() is True and brain.warmup() is True


def test_mlx_chat_forwards_repetition_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm

    seen: list[dict] = []
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: seen.append(kw) or MagicMock(text="ok"))
    brain = LocalBrain(IppokoConfig())
    brain._model, brain._processor = object(), object()
    brain._tokenizer = MagicMock(apply_chat_template=MagicMock(return_value="<prompt>"))
    brain.chat([{"role": "user", "content": "hi"}], repetition_penalty=1.15)
    assert seen[-1]["repetition_penalty"] == 1.15 and seen[-1]["repetition_context_size"] == 512
    brain.chat([{"role": "user", "content": "hi"}])
    assert "repetition_penalty" not in seen[-1]


def test_native_host_lists_reports_and_switches_local_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    d = MagicMock()
    host = make_host(cfg, d)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    host._send_model_catalog()
    payload = host.bridge.send.call_args[0][0]
    assert payload["type"] == "model_catalog"
    assert [m["id"] for m in payload["local_models"]] == [QWEN4, LLAMA8, QWEN8, QWEN14, MISTRAL24, QWEN30]
    assert payload["local_models"][4] == {"id": MISTRAL24, "label": "Mistral Small 3.2 24B", "note": "", "quality": "good", "engine": "mlx",
                                          "size_bytes": 0, "ram_gb": 15, "min_ram_gb": 29, "downloaded": False, "is_utility": False}
    assert host._meta()["local_model"] == QWEN4

    host._on_message({"type": "set_local_model", "id": MISTRAL24})
    d.switch_local_model.assert_called_once_with(find_local_model(MISTRAL24))
    host._on_message({"type": "set_local_model", "id": "not/a-model"})
    d.switch_local_model.assert_called_once()


def test_app_always_lists_the_model_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.local_llm.model = "someone/My-Chat-Model-4bit"
    host = make_host(cfg, MagicMock())
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    host._send_model_catalog()
    listed = host.bridge.send.call_args[0][0]["local_models"]
    assert [m["id"] for m in listed] == [QWEN4, LLAMA8, QWEN8, QWEN14, MISTRAL24, QWEN30, cfg.local_llm.model]
    assert listed[-1]["label"] == "My Model"


def test_custom_models_get_readable_names_and_ram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    cfg.local_llm.model_choices = ["My Pick (Spicy) = a/Some-Long-Repo-4bit", "b/Foo-Small-3.2-24B-Instruct-2506-MLX-mixed_3_4", "c/Offline-12B-mlx-4Bit"]
    cfg.local_llm.model = "a/Some-Long-Repo-4bit"
    host = make_host(cfg, MagicMock())
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(models_mod, "_download_sizes", {})
    repos = {"a/Some-Long-Repo-4bit": 8_900_000_000, "b/Foo-Small-3.2-24B-Instruct-2506-MLX-mixed_3_4": 11_800_000_000}

    def model_info(_api, repo: str, **_kw):  # noqa: ANN001, ANN202
        if repo not in repos:
            raise OSError("offline")
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename="m.safetensors", size=repos[repo]), SimpleNamespace(rfilename="demo.mp4", size=10**10)])

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)
    host._refresh_local_models()
    rows = [(m["label"], m["note"], m["ram_gb"]) for m in host.bridge.send.call_args[0][0]["local_models"]]
    assert rows == [("Qwen3-VL 4B", "always loaded", 5), ("My Pick", "Spicy", 11), ("Foo Small 3.2 24B", "", 14), ("Offline 12B", "", 0)]
    assert current_local_model(cfg).label == "My Pick"


def test_app_sees_download_progress_until_it_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = IppokoConfig(root_dir=tmp_path)
    hub = tmp_path / "hub"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(models_mod, "_download_sizes", {QWEN8: 500})
    partial = hub / f"models--{QWEN8.replace('/', '--')}" / "blobs"
    partial.mkdir(parents=True)
    (partial / "x.incomplete").write_bytes(b"w" * 120)
    brain = LocalBrain(cfg)
    host = make_host(cfg, MagicMock(local_brain=brain))

    def download(_repo: str, *, local_files_only: bool = False) -> Path:
        if local_files_only:
            raise FileNotFoundError
        assert host._report_download("") == QWEN8
        raise OSError("connection lost")

    monkeypatch.setattr("mlx_vlm.utils.get_model_path", download)
    with pytest.raises(OSError, match="connection lost"):
        brain._load_mlx(QWEN8)
    host.bridge.send.assert_called_once_with({"type": "local_model_download", "id": QWEN8, "size_bytes": 120, "total_bytes": 500})
    assert host._report_download(QWEN8) == ""
    assert [c.args[0]["type"] for c in host.bridge.send.call_args_list[1:]] == ["local_model_download", "model_catalog"]
    assert host.bridge.send.call_args_list[1].args[0]["id"] == ""


def test_chat_quality_follows_model_size() -> None:
    names = ["Qwen3-VL 4B", "Qwen3-VL 8B", "Foo 12B R1", "Qwen3 14B", "Mistral Small 3.2 24B", "Qwen3 30B-A3B MoE", "Mystery"]
    ratings = [models_mod.chat_quality(LocalModelChoice(id="a/b", label=n, engine="mlx", repo="a/b")) for n in names]
    assert ratings == ["bad", "less bad", "decent", "decent", "good", "good", ""]
    assert models_mod.chat_quality(LocalModelChoice(id="a/b", label="Mine", engine="mlx", repo="a/Foo-12B-4bit")) == "decent"


def test_a_partial_snapshot_does_not_count_as_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A folder with only a README made Ippoko skip the download and fail to load the model."""
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    choice = find_local_model(QWEN8)
    snapshot = tmp_path / f"models--{QWEN8.replace('/', '--')}" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    monkeypatch.setattr("mlx_vlm.utils.get_model_path", lambda *_a, **_k: snapshot)

    def cached() -> bool:
        assert models_mod.is_downloaded(choice) == (local_llm_mod.cached_mlx_snapshot(QWEN8) is not None)
        return models_mod.is_downloaded(choice)

    (snapshot / "README.md").write_text("hi")
    assert not cached()
    (snapshot / "config.json").write_text("{}")
    assert not cached()
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"w")
    assert not cached(), "one shard is still missing"
    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"w")
    assert cached()

    for shard in snapshot.glob("*.safetensors"):
        shard.unlink()
    (snapshot / "model.safetensors").write_bytes(b"w")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}))
    assert cached(), "Qwen3-VL 4B's index names shards its repo doesn't have"


def test_model_choices_replace_the_built_in_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[local_llm]\nmodel = "a/One"\nmodel_choices = ["a/One", "b/Two"]\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    d = MagicMock()
    host = make_host(cfg, d)
    hub = tmp_path / "hub"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hub))
    (hub / "models--b--Two").mkdir(parents=True)
    (hub / "models--b--Two" / "w").write_bytes(b"w" * 70)
    host._send_model_catalog()
    listed = host.bridge.send.call_args[0][0]["local_models"]
    assert [(m["id"], m["size_bytes"]) for m in listed] == [(QWEN4, 0), ("a/One", 0), ("b/Two", 70)]

    host._on_message({"type": "set_local_model", "id": "b/Two"})
    assert d.switch_local_model.call_args[0][0].repo == "b/Two"
    host._on_message({"type": "delete_local_model", "id": "b/Two"})
    assert wait_for(lambda: not (hub / "models--b--Two").exists())


@pytest.fixture()
def switch_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IPPOKO_HOME", str(tmp_path))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[local_llm]\nmodel = "{QWEN4}"\n', encoding="utf-8")
    cfg = load_config(str(cfg_path))
    states: list[tuple[DaemonState, str]] = []
    d = make_daemon(cfg, _on_changed=None, _on_state=lambda s, detail: states.append((s, detail)))
    d.local_brain.reload.return_value = True
    on_setting_change(cfg, d._on_setting_changed)
    sync_from_disk(cfg)  # snapshot what is on disk, as the running daemon does
    return cfg, cfg_path, d, states


def test_app_switch_reloads_once_and_returns_to_listening(switch_daemon, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, cfg_path, d, states = switch_daemon
    monkeypatch.setattr(daemon_mod, "is_local_model_cached", lambda _c: True)
    assert d.switch_local_model(find_local_model(MISTRAL24)) is True
    assert wait_for(lambda: states[-1][0] == DaemonState.IDLE)
    assert d.local_brain.reload.call_count == 1
    d.t3.reset_thread.assert_called_once()
    d.t3.invalidate_local_hub_cache.assert_called_once()
    d.t3.prewarm_local_hub.assert_called_once_with(background=True)
    short = find_local_model(MISTRAL24).label
    assert (DaemonState.STARTING, f"Warming up {short}...") in states
    assert MISTRAL24 in cfg_path.read_text(encoding="utf-8")
    assert sync_from_disk(cfg) is False, "our own write is not seen as an external edit"
    assert d.switch_local_model(find_local_model(MISTRAL24)) is False
    assert d.local_brain.reload.call_count == 1


def test_app_switch_to_uncached_model_shows_downloading_then_warming(
    switch_daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _cfg_path, d, states = switch_daemon
    monkeypatch.setattr(daemon_mod, "is_local_model_cached", lambda _c: False)

    def fake_reload(*, on_phase=None) -> bool:
        if on_phase:
            on_phase("downloading")
            on_phase("warming")
        return True

    d.local_brain.reload.side_effect = fake_reload
    assert d.switch_local_model(find_local_model(LLAMA8)) is True
    assert wait_for(lambda: states[-1][0] == DaemonState.IDLE)
    short = find_local_model(LLAMA8).label
    dl_idx = states.index((DaemonState.DOWNLOADING, f"Downloading {short}..."))
    warm_idx = states.index((DaemonState.STARTING, f"Warming up {short}..."))
    assert dl_idx < warm_idx < len(states) - 1


def test_external_config_edit_reloads_and_failure_notifies(switch_daemon, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, cfg_path, d, states = switch_daemon
    notes: list[str] = []
    monkeypatch.setattr(daemon_mod, "send_macos_notification", lambda title, msg, *a: notes.append(msg))
    d.local_brain.reload.return_value = False
    cfg_path.write_text(f'[local_llm]\nmodel = "{QWEN8}"\n', encoding="utf-8")
    os.utime(cfg_path, (1, 1))
    assert sync_from_disk(cfg) is True
    assert wait_for(lambda: bool(notes)) and wait_for(lambda: states[-1][0] == DaemonState.IDLE)
    assert d.local_brain.reload.call_count == 1 and "Qwen3-VL 8B" in notes[0]
    d.t3.prewarm_local_hub.assert_not_called()


def test_daemon_stop_shuts_down_the_local_model() -> None:
    d = make_daemon(scheduler=MagicMock(), watcher=MagicMock(), _file_watch=None, _caffeinate_proc=None)
    d.stop()
    d.local_brain.close.assert_called_once()


def test_text_only_mlx_model_gets_fallback_chat_template_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlx_vlm
    import mlx_vlm.utils

    class BareTokenizer:
        chat_template = None

        def apply_chat_template(self, messages, **_kw) -> str:
            assert self.chat_template is not None
            return "[INST] hi [/INST]"

    tok = BareTokenizer()
    phases: list[str] = []
    monkeypatch.setattr(local_llm_mod, "cached_mlx_snapshot", lambda _repo: None)
    monkeypatch.setattr(mlx_vlm.utils, "get_model_path", lambda _repo: tmp_path)
    monkeypatch.setattr(mlx_vlm, "load", lambda _repo: (object(), tok))
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: MagicMock(text="OK"))
    cfg = IppokoConfig()
    cfg.local_llm.model = QWEN14
    brain = LocalBrain(cfg)
    assert brain.warmup(on_phase=phases.append) is True
    assert phases == ["downloading", "warming"]
    assert brain._tokenizer is tok and "[INST]" in tok.chat_template


def test_cached_mlx_snapshot_uses_get_model_path_local_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm.utils

    assert local_llm_mod.cached_mlx_snapshot(str(tmp_path)) == tmp_path

    seen: list[tuple[str, bool]] = []

    def fake_get_model_path(repo: str, *, local_files_only: bool = False, **_kw) -> Path:
        seen.append((repo, local_files_only))
        if repo == "org/missing":
            raise FileNotFoundError("not cached")
        return tmp_path

    monkeypatch.setattr(mlx_vlm.utils, "get_model_path", fake_get_model_path)
    assert local_llm_mod.cached_mlx_snapshot("org/missing") is None
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"w")
    assert local_llm_mod.cached_mlx_snapshot("org/cached") == tmp_path
    assert seen == [("org/missing", True), ("org/cached", True)]


def test_cached_mlx_model_skips_downloading_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx_vlm
    import mlx_vlm.utils

    tok = MagicMock(chat_template="{{ bos_token }}")
    tok.apply_chat_template.return_value = "hi"
    phases: list[str] = []
    monkeypatch.setattr(local_llm_mod, "cached_mlx_snapshot", lambda _repo: tmp_path)
    monkeypatch.setattr(mlx_vlm.utils, "get_model_path", lambda _repo: (_ for _ in ()).throw(AssertionError("should not download")))
    loaded_paths: list[str] = []
    monkeypatch.setattr(mlx_vlm, "load", lambda path: (loaded_paths.append(path), (object(), tok))[1])
    monkeypatch.setattr(mlx_vlm, "generate", lambda *a, **kw: MagicMock(text="OK"))
    cfg = IppokoConfig()
    cfg.local_llm.model = LLAMA8
    brain = LocalBrain(cfg)
    assert brain.warmup(on_phase=phases.append) is True
    assert phases == ["warming"] and loaded_paths == [str(tmp_path), str(tmp_path)]


class _SseHandler(BaseHTTPRequestHandler):
    """Streams `turns[n]` to the n-th request: text to send, "[DONE]", or "hold" (wait until the client hangs up)."""

    turns: list[list[str]] = []
    bodies: list[dict] = []
    hung_up = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        self.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        turn = self.turns[len(self.bodies) - 1]
        if turn == ["500"]:
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices": [{"delta": {"role": "assistant", "content": null}}]}\n\n: keep-alive\n\n')
        for text in turn:
            if text == "hold":
                assert self.connection.recv(1) == b""
                self.hung_up.set()
                return
            event = text if text == "[DONE]" else json.dumps({"choices": [{"delta": {"content": text}}]})
            self.wfile.write(f"data: {event}\n\n".encode())
            self.wfile.flush()

    def log_message(self, *_args) -> None:
        pass


@pytest.fixture()
def sse(tmp_path: Path):
    """`sse(turn, ...)` is a backend whose fake server answers with those turns and whose process has died."""
    _SseHandler.bodies, _SseHandler.hung_up = [], threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SseHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def backend(*turns: list[str]) -> LlamaServerBackend:
        _SseHandler.turns = list(turns)
        b = LlamaServerBackend(IppokoConfig(root_dir=tmp_path), GGUF_CHOICE)
        b.port = server.server_address[1]
        b._proc = MagicMock(poll=MagicMock(return_value=None))
        b.start = MagicMock()
        return b

    yield backend
    server.shutdown()


HI = [{"role": "user", "content": "hi"}]


def test_streamed_chat_gives_the_whole_text_each_time_it_grows(sse) -> None:
    seen: list[str] = []
    assert sse(["Hi", " thé", "re.", "[DONE]"]).chat(HI, slot=0, json_object=True, on_text=seen.append) == "Hi thére."
    assert seen == ["Hi", "Hi thé", "Hi thére."]
    assert _SseHandler.bodies[0]["stream"] is True and _SseHandler.bodies[0]["id_slot"] == 0


def test_streamed_chat_restarts_a_dead_server_once_but_never_after_text(sse) -> None:
    backend = sse([], ["Hi.", "[DONE]"])
    assert backend.chat(HI, on_text=lambda _text: None) == "Hi."
    backend.start.assert_called_once()

    backend, seen = sse([], [], ["Never asked for", "[DONE]"]), []
    _SseHandler.bodies.clear()
    with pytest.raises(OSError):
        backend.chat(HI, on_text=seen.append)
    assert len(_SseHandler.bodies) == 2 and seen == []

    backend = sse(["Hi the"], ["Hi again.", "[DONE]"])
    _SseHandler.bodies.clear()
    with pytest.raises(OSError):
        backend.chat(HI, on_text=seen.append)
    assert seen == ["Hi the"] and len(_SseHandler.bodies) == 1
    backend.start.assert_not_called()

    backend = sse(["500"])
    _SseHandler.bodies.clear()
    with pytest.raises(RuntimeError, match="500"):
        backend.chat(HI, on_text=seen.append)
    backend.start.assert_not_called()


@pytest.mark.parametrize("sent", [["Hi"], []])
def test_cancelling_a_streamed_chat_hangs_up(sse, sent: list[str]) -> None:
    signal = threading.Event()
    threading.Timer(0.2, signal.set).start()
    with cancellable(signal), pytest.raises(TurnCancelled):
        sse([*sent, "hold"]).chat(HI, on_text=lambda _text: None)
    assert _SseHandler.hung_up.wait(2), "llama-server stops generating when the connection closes"
    assert wait_for(lambda: not [t for t in threading.enumerate() if t.name == "cancellable-call"], 2)
