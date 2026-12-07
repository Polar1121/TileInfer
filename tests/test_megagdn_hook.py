from __future__ import annotations

import types

import tileinfer.bridge.megagdn_staged as megagdn
from tileinfer.bridge import compat_hooks
from tileinfer.providers.candidates import CANDIDATES


def test_missing_patch_dir_fails_closed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_MEGAGDN_PATCH_DIR", str(tmp_path / "missing"))
    result = megagdn.install()
    # impl_table decides success from ``result.ok``; ``failed`` alone must never read as OK.
    assert result.ok is False
    assert "patch_dir" in result.failed
    assert megagdn._STATE["installed"] is False


def test_inactive_patch_fails_closed(tmp_path, monkeypatch) -> None:
    (tmp_path / "apply.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("TILEINFER_MEGAGDN_PATCH_DIR", str(tmp_path))
    # apply_pto_patch swallows its own exceptions; the bridge must not trust a silent no-op.
    fake_apply = types.SimpleNamespace(
        apply_pto_patch=lambda: None, is_pto_patch_active=lambda: False
    )
    monkeypatch.setattr(megagdn, "_load_apply", lambda _dir: fake_apply)
    monkeypatch.setattr(
        megagdn,
        "importlib",
        types.SimpleNamespace(util=types.SimpleNamespace(find_spec=lambda _name: object())),
    )
    result = megagdn.install()
    assert result.ok is False
    assert "PTO patch inactive" in result.detail
    assert "apply" in result.failed


def test_declared_in_hook_and_candidate_registries() -> None:
    entry = compat_hooks.HOOKS["megagdn_staged"]
    assert entry.installer == "tileinfer.bridge.megagdn_staged:install"
    assert entry.disable_env == "TILEINFER_DISABLE_MEGAGDN_STAGED"
    spec = next(p for p in CANDIDATES if p.name == "tileinfer.megagdn_staged")
    assert spec.status == "candidate"
    assert [action.hook for action in spec.install_actions] == ["megagdn_staged"]
