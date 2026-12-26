import pytest

from stream_log.engine.hardware import Tier
from stream_log.engine.llm_server import model_identity, server_args
from stream_log.engine.models import load_manifest
from stream_log.engine.models.manifest import ManifestError
from stream_log.engine.models.user import user_file


def _write(home, text):
    user_file(home).write_text(text, encoding="utf-8")


def test_no_file_is_the_bundled_manifest(tmp_path):
    manifest = load_manifest(tmp_path)
    assert manifest.user_error is None
    assert manifest.get("gemma4-12b").origin == "bundled"
    with pytest.raises(ManifestError, match="unknown model"):
        manifest.get("nope")


def test_add_and_tune(tmp_path):
    gguf = tmp_path / "mine.gguf"
    gguf.write_bytes(b"GGUF")
    _write(tmp_path, f"""
[[model]]
id = "my-llm"
source = 'file:{gguf}'
serve = {{ context = 8192, always_reasons = true }}
train_base = "org/old-key"  # from an older model file

[[model]]
id = "gemma4-12b"
serve = {{ context = 12288 }}
files = ["x.gguf"]
train_base = "org/old-key"

[tiers.high.roles.fast]
events = ["my-llm"]
""")
    manifest = load_manifest(tmp_path)
    mine = manifest.get("my-llm")
    assert mine.origin == "user" and mine.kind == "llm" and mine.local_file == gguf
    assert mine.is_downloaded(tmp_path / "models")
    args = server_args(mine, tmp_path / "models")
    assert args[args.index("-m") + 1] == str(gguf) and args[args.index("-c") + 1] == "8192"
    tuned = manifest.get("gemma4-12b")
    assert tuned.serve == {"context": 12288} and tuned.files != ["x.gguf"]  # weights stay
    roles = manifest.tiers[Tier.HIGH].mode_roles("fast")
    assert roles == {"events": ["my-llm"]}


def test_a_bad_file_is_reported_not_fatal(tmp_path):
    _write(tmp_path, '[[model]]\nid = "x"\n')  # no source
    manifest = load_manifest(tmp_path)
    assert manifest.user_error and "source" in manifest.user_error
    assert "gemma4-12b" in manifest.models


def test_adapter_runs_on_its_base(tmp_path):
    models = tmp_path / "models"
    (models / "gemma4-12b").mkdir(parents=True)
    (models / "gemma4-12b" / "gemma-4-12b-it-UD-Q4_K_XL.gguf").write_bytes(b"GGUF")
    (models / "gemma4-12b" / "mmproj-F16.gguf").write_bytes(b"GGUF")
    (models / "gemma4-12b-lora-1").mkdir()
    _write(tmp_path, '[[model]]\nid = "gemma4-12b-lora-1"\nsource = "trained:run"\n'
                     'base = "gemma4-12b"\n')
    adapter = load_manifest(tmp_path).get("gemma4-12b-lora-1")
    assert adapter.origin == "trained" and not adapter.is_downloaded(models)  # no adapter yet
    (models / "gemma4-12b-lora-1" / "adapter.gguf").write_bytes(b"GGUF-LORA")
    assert adapter.is_downloaded(models)
    args = server_args(adapter, models)
    assert args[args.index("-m") + 1].endswith("gemma-4-12b-it-UD-Q4_K_XL.gguf")
    assert args[args.index("--lora") + 1].endswith("adapter.gguf")
    assert args[args.index("--alias") + 1] == "gemma4-12b-lora-1"
    assert "gemma4-12b-lora-1" in model_identity(adapter, models)


def test_an_adapter_needs_an_llm_base(tmp_path):
    _write(tmp_path, '[[model]]\nid = "a"\nsource = "trained:x"\nbase = "siglip-base"\n')
    assert "base" in load_manifest(tmp_path).user_error
