from __future__ import annotations

import atexit
import base64
import contextlib
import http.client
import json
import logging
import mimetypes
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ippoko.cancel import run_cancellable
from ippoko.config import IppokoConfig, write_atomic
from ippoko.models import LocalModelChoice

log = logging.getLogger("ippoko.llama_server")

HEALTH_TIMEOUT_SEC = 120.0
REQUEST_TIMEOUT_SEC = 180.0


def find_llama_server(config: IppokoConfig) -> str:
    configured = str(config.local_llm.llama_server_path or "").strip()
    candidates = [
        str(Path(configured).expanduser()) if configured else "",
        "/opt/homebrew/bin/llama-server",
        shutil.which("llama-server") or "",
        str(Path("~/.local/llama.cpp-unsloth/current/llama-server").expanduser()),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise RuntimeError(
        "llama-server not found. Install it (brew install llama.cpp) or set [local_llm] llama_server_path in config.toml."
    )


def is_llama_model_cached(choice: LocalModelChoice) -> bool:
    from huggingface_hub import hf_hub_download

    files = [f for f in (choice.gguf_file, choice.mmproj_file, choice.draft_file) if f]
    if not files:
        return False
    for filename in files:
        try:
            hf_hub_download(repo_id=choice.repo, filename=filename, local_files_only=True)
        except Exception:
            return False
    return True


def resolve_weight(repo: str, filename: str, *, on_download: Callable[[], None] | None = None) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo, filename=filename, local_files_only=True)
    except Exception:
        log.info("Downloading %s from %s...", filename, repo)
        if on_download is not None:
            on_download()
        return hf_hub_download(repo_id=repo, filename=filename)


def pick_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_GGUF_TEMPLATE_KEY = b"tokenizer.chat_template"
_INKLING_TEXT_PREFIX = (
    '{%- if add_generation_prompt and (reasoning_effort is defined and reasoning_effort in ("none", 0, 0.0)) -%}'
    '{{- "<|message_model|><|content_text|>" -}}'
    '{%- endif -%}'
)


def prepare_chat_template(gguf_path: str, *, out_dir: Path, reasoning_effort: str) -> str:
    if reasoning_effort != "none":
        return ""
    path = Path(gguf_path)
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as f:
            blob = f.read(32_000_000)
    except OSError:
        return ""
    idx = blob.find(_GGUF_TEMPLATE_KEY)
    if idx < 0:
        return ""
    pos = idx + len(_GGUF_TEMPLATE_KEY)
    if pos + 12 > len(blob):
        return ""
    vtype, slen = struct.unpack_from("<IQ", blob, pos)
    if vtype != 8 or pos + 12 + slen > len(blob):
        return ""
    tmpl = blob[pos + 12 : pos + 12 + slen].decode("utf-8", errors="strict")
    if "<|content_text|>" not in tmpl or "add_generation_prompt" in tmpl:
        return ""
    out_path = out_dir / f"{path.stem}.no_think.jinja"
    write_atomic(out_path, tmpl + "\n" + _INKLING_TEXT_PREFIX + "\n")
    return str(out_path)


def build_command(
    binary: str,
    choice: LocalModelChoice,
    *,
    model: str,
    mmproj: str,
    draft: str,
    port: int,
    ctx_size: int,
    chat_template_file: str = "",
) -> list[str]:
    cmd = [binary, "--model", model]
    if mmproj:
        cmd += ["--mmproj", mmproj]
    if draft and choice.spec_type:
        cmd += ["--model-draft", draft, "--spec-type", choice.spec_type, "--spec-draft-n-max", "3", "--n-gpu-layers-draft", "99"]
    cmd += [
        "--jinja", "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--parallel", "2",
        "--cache-ram", "1024", "--ctx-size", str(ctx_size), "--n-gpu-layers", "99", "--host", "127.0.0.1", "--port",
        str(port),
    ]
    if chat_template_file:
        cmd += ["--chat-template-file", chat_template_file]
    if choice.reasoning_effort:
        cmd += ["--no-reasoning-preserve", "--chat-template-kwargs", json.dumps({"reasoning_effort": choice.reasoning_effort})]
    return cmd


def _image_part(path: str) -> dict[str, Any]:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def with_images(messages: list[dict[str, Any]], images: list[str]) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages]
    idx = max((i for i, m in enumerate(out) if m.get("role") == "user"), default=None)
    if idx is None:
        out.append({"role": "user", "content": ""})
        idx = len(out) - 1
    content = out[idx].get("content")
    text_parts = (
        [p for p in content if isinstance(p, dict) and p.get("type") == "text"]
        if isinstance(content, list)
        else [{"type": "text", "text": str(content or "")}]
    )
    out[idx]["content"] = [*(_image_part(p) for p in images), *text_parts]
    return out


def _content(data: dict[str, Any], key: str) -> str:
    choices = data.get("choices") or [{}]
    return str((choices[0].get(key) or {}).get("content") or "")


class LlamaServerBackend:
    def __init__(self, config: IppokoConfig, choice: LocalModelChoice) -> None:
        self.config, self.choice = config, choice
        self.port = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.RLock()
        self._atexit_registered = False

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def _log_path(self) -> Path:
        return self.config.logs_dir / "llama-server.log"

    def _log_tail(self, lines: int = 20) -> str:
        try:
            return "\n".join(self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
        except OSError:
            return "(no llama-server.log)"

    def start(self, *, on_phase: Callable[[str], None] | None = None) -> None:
        with self._lock:
            if self.running:
                return
            self.stop()
            c, llm = self.choice, self.config.local_llm
            binary = find_llama_server(self.config)
            notify_download = (lambda: on_phase("downloading")) if on_phase else None
            model = resolve_weight(c.repo, c.gguf_file, on_download=notify_download)
            mmproj = resolve_weight(c.repo, c.mmproj_file, on_download=notify_download) if c.mmproj_file else ""
            draft = resolve_weight(c.repo, c.draft_file, on_download=notify_download) if c.draft_file else ""
            if on_phase:
                on_phase("warming")
            self.port = pick_port(int(llm.llama_port))
            tmpl_file = prepare_chat_template(model, out_dir=self.config.data_dir, reasoning_effort=c.reasoning_effort)
            cmd = build_command(
                binary, c, model=model, mmproj=mmproj, draft=draft, port=self.port, ctx_size=int(llm.llama_ctx_size),
                chat_template_file=tmpl_file,
            )
            log.info("Starting llama-server for %s on port %d", c.label, self.port)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("ab") as out:
                self._proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
            self._wait_healthy()

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + HEALTH_TIMEOUT_SEC
        url = f"http://127.0.0.1:{self.port}/health"
        while time.monotonic() < deadline:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                code = proc.returncode if proc else None
                self._proc = None
                raise RuntimeError(f"llama-server exited (code {code}) while loading:\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        log.info("llama-server ready (%s)", self.choice.label)
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"llama-server did not become healthy in {HEALTH_TIMEOUT_SEC:.0f}s:\n{self._log_tail()}")

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is None or proc.poll() is not None:
                return
            log.info("Stopping llama-server (pid %d)", proc.pid)
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 384,
        temperature: float = 0.2,
        repetition_penalty: float | None = None,
        json_object: bool = False,
        images: list[str] | None = None,
        slot: int | None = None,
        reasoning_effort: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "messages": with_images(messages, images) if images else messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": True,
        }
        if slot is not None:
            body["id_slot"] = slot
        if repetition_penalty is not None:
            body.update(
                repeat_penalty=repetition_penalty,
                repeat_last_n=512,
                presence_penalty=0.25,
                dry_multiplier=0.25,
                dry_allowed_length=3,
            )
        if json_object:
            body["response_format"] = {"type": "json_object"}
        effort = reasoning_effort if reasoning_effort is not None else self.choice.reasoning_effort
        if effort:
            body["reasoning_effort"] = effort
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        if not self.running:
            self.start()
        streamed = False

        def ask() -> str:
            if on_text is None:
                return _content(self._post("/v1/chat/completions", body), "message").strip()

            def pass_on(text: str) -> None:
                nonlocal streamed
                streamed = True
                on_text(text.strip())

            return self._stream("/v1/chat/completions", {**body, "stream": True}, pass_on).strip()

        proc = self._proc
        try:
            return ask()
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, OSError):
            if streamed or not self._exited_within(proc, 2.0):
                raise
            log.warning("llama-server died; restarting once.")
            self.start()
            return ask()

    @staticmethod
    def _exited_within(proc: subprocess.Popen[bytes] | None, seconds: float) -> bool:
        if proc is None:
            return True
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            return False
        return True

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        def fetch() -> dict[str, Any]:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
                return json.loads(resp.read().decode("utf-8"))

        return run_cancellable(fetch)

    def _stream(self, path: str, body: dict[str, Any], on_text: Callable[[str], None]) -> str:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=REQUEST_TIMEOUT_SEC)
        conn.connect()
        sock = conn.sock

        def fetch() -> str:
            conn.request("POST", path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
            with conn.getresponse() as resp:
                if resp.status != 200:
                    raise RuntimeError(f"llama-server answered {resp.status}: {resp.read(500).decode('utf-8', 'replace')}")
                text = ""
                for line in resp:
                    data = line.removeprefix(b"data:").strip()
                    if data == b"[DONE]":
                        return text
                    if line.startswith(b"data:") and (new := _content(json.loads(data), "delta")):
                        text += new
                        on_text(text)
            raise ConnectionError("llama-server closed the stream before the reply ended")

        try:
            return run_cancellable(fetch)
        except http.client.HTTPException as exc:
            raise ConnectionError(f"llama-server broke off: {exc!r}") from exc
        finally:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)  # a cancelled `fetch` may still be reading, and close() would wait for it
            conn.close()
