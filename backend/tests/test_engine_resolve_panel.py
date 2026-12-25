import json
import time

import pytest

from stream_log.engine import llm_server, pipeline
from stream_log.engine.config import Paths
from stream_log.engine.hardware import Tier
from stream_log.engine.llm import LlmClient
from stream_log.engine.models.manifest import parse_manifest
from stream_log.engine.project import create_project

_LLM = {"kind": "llm", "runtime": "llama.cpp", "size_gb": 1.0, "license": "MIT",
        "license_verified": True, "commercial_ok": True, "phase": 2, "purpose": "test",
        "files": ["*.gguf"]}
_ROLES = {"events": ["llm-a", "llm-b"]}


def test_a_panel_model_without_its_gguf_is_skipped(tmp_path, monkeypatch):
    manifest = parse_manifest({
        "model": [{**_LLM, "id": i, "source": f"hf:example/{i}"} for i in ("llm-a", "llm-b")],
        "tiers": {tier.value: {"asr": "llm-a", "verbatim_asr": "llm-a", "llm_default": "llm-a",
                               "llm_ensemble": ["llm-a", "llm-b"], "modes": ["fast"],
                               "roles": {"fast": _ROLES}} for tier in Tier},
    })
    paths = Paths(tmp_path).ensure()
    (paths.models / "llm-a").mkdir()
    (paths.models / "llm-a" / "A-Q4.gguf").write_bytes(b"GGUF")
    (paths.models / "llm-b").mkdir()
    (paths.models / "llm-b" / "mmproj-F16.gguf").write_bytes(b"GGUF")  # matches, but no model
    monkeypatch.delenv("STREAM_LOG_LLM_URL", raising=False)
    monkeypatch.setattr(pipeline, "load_manifest", lambda: manifest)
    monkeypatch.setattr(pipeline, "detect", lambda home: None)
    monkeypatch.setattr(pipeline, "choose_tier", lambda info: Tier.HIGH)
    monkeypatch.setattr(llm_server, "find_exe", lambda exe, home: tmp_path / "llama-server.exe")
    said = []

    panel = pipeline.resolve_panel(paths, create_project(paths, "p", {}), pipeline.Settings(),
                                   said.append)

    assert [m.id for m in panel.events] == ["llm-a"]
    assert any("llm-b" in line and "skipped" in line for line in said)


def test_the_server_from_the_environment_comes_first(tmp_path, monkeypatch):
    client = LlmClient("http://127.0.0.1:9/v1", "mine")
    monkeypatch.setenv("STREAM_LOG_LLM_URL", client.base_url)
    monkeypatch.setattr(pipeline, "find_llm",
                        lambda url=None, model=None: client if url == client.base_url else None)
    monkeypatch.setattr(pipeline, "load_manifest", lambda: pytest.fail("models not needed"))
    paths = Paths(tmp_path).ensure()
    panel = pipeline.resolve_panel(paths, create_project(paths, "p", {}), pipeline.Settings(),
                                   lambda text: None)
    assert [m.id for m in panel.events] == ["mine"]


def test_a_mistake_in_models_toml_is_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("STREAM_LOG_HOME", str(tmp_path))
    monkeypatch.delenv("STREAM_LOG_LLM_URL", raising=False)
    monkeypatch.setattr(pipeline, "detect", lambda home: None)
    monkeypatch.setattr(pipeline, "choose_tier", lambda info: Tier.HIGH)
    monkeypatch.setattr(pipeline, "find_llm", lambda *args: None)
    (tmp_path / "models.toml").write_text('[[model]]\nid = "x"\n', encoding="utf-8")
    paths = Paths(tmp_path).ensure()
    said = []
    pipeline.resolve_panel(paths, create_project(paths, "p", {}), pipeline.Settings(), said.append)
    assert any("models.toml ignored" in line for line in said)


def test_the_same_chat_keeps_the_later_stages_fresh(tmp_path):
    paths = Paths(tmp_path).ensure()
    project = create_project(paths, "p", {"media": {"duration": 60.0}})
    chat = tmp_path / "chat.json"

    def imported(*texts):
        chat.write_text(json.dumps({"comments": [
            {"content_offset_seconds": 1, "commenter": {"name": "ann"}, "message": {"body": text}}
            for text in texts]}), encoding="utf-8")
        pipeline.import_chat(project, chat)
        return project.meta["chat"]["imported"]

    first = imported("hi")
    time.sleep(0.05)
    assert imported("hi") == first
    assert imported("hi", "more") != first
