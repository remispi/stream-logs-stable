"""The user's own model file, `<data home>/models.toml`, written by hand: models to add, LoRA
adapters, and the models each mode uses on this machine's tier.

It has the bundled manifest's shape:

    [[model]]                      # a new LLM: a GGUF from Hugging Face or a file on disk
    id = "qwen3-14b"
    source = "hf:unsloth/Qwen3-14B-GGUF"
    files = ["Qwen3-14B-UD-Q4_K_XL.gguf"]

    [[model]]                      # same id as a bundled model: only the keys given change
    id = "gemma4-12b"
    serve = { context = 12288 }

    [tiers.high.roles.best]        # the models of one mode
    events = ["gemma4-26b-a4b", "qwen3-14b"]

A new LLM only needs `id` and `source`; the rest has defaults (kind "llm", runtime llama.cpp).
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

USER_FILE = "models.toml"
LLM_DEFAULTS = {
    "kind": "llm", "runtime": "llama.cpp", "size_gb": 0.0, "license": "unknown",
    "license_verified": False, "commercial_ok": False, "phase": 3, "purpose": "",
}
# Keys of a bundled model the user may change (its weights and licence stay as shipped).
TUNABLE = {"serve", "purpose"}


def user_file(home: Path) -> Path:
    return home / USER_FILE


def read_user(home: Path) -> dict:
    path = user_file(home)
    if not path.is_file():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def merge(bundled: dict, user: dict) -> dict:
    """Bundled manifest data + the user's file -> data for `parse_manifest`."""
    data = copy.deepcopy(bundled)
    by_id = {m["id"]: m for m in data.get("model", [])}
    for raw in user.get("model", []):
        if not isinstance(raw, dict) or not raw.get("id"):
            raise ValueError("every [[model]] needs an id")
        known = by_id.get(raw["id"])
        if known is not None:  # a bundled model: tune it
            for key in TUNABLE & set(raw):
                known[key] = copy.deepcopy(raw[key])
            continue
        if not raw.get("source"):
            raise ValueError(f"{raw['id']}: needs a source (hf:<repo>, file:<path>)")
        entry = {**LLM_DEFAULTS, **copy.deepcopy(raw)}
        entry.pop("base_entry", None)
        entry.pop("train_base", None)  # a key of older model files
        entry["origin"] = "trained" if entry["source"].startswith("trained:") else "user"
        data.setdefault("model", []).append(entry)
        by_id[entry["id"]] = entry
    for tier, given in (user.get("tiers") or {}).items():
        preset = data.get("tiers", {}).get(tier)
        if preset is None or not isinstance(given, dict):
            raise ValueError(f"unknown tier {tier!r}")
        if "default_mode" in given:
            preset["default_mode"] = given["default_mode"]
        for mode, roles in (given.get("roles") or {}).items():
            current = preset.setdefault("roles", {}).setdefault(mode, {})
            for role, ids in roles.items():
                current[role] = list(ids)
            # Models a mode uses are part of the tier.
            for ids in roles.values():
                preset["llm_ensemble"] = list(dict.fromkeys([*preset["llm_ensemble"], *ids]))
    return data
