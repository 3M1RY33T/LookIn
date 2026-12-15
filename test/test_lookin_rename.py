"""The Tensor Serve -> LookIn rename keeps old names working as deprecated aliases."""

import json
import subprocess
import sys
import warnings

import pytest

import api.config as cfg
from api.env import getenv


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CONFIG_FILE", str(tmp_path / "config.json"))
    monkeypatch.setattr(cfg, "SECRET_KEY_FILE", ".lookin_config.key")
    monkeypatch.setattr(cfg, "LEGACY_SECRET_KEY_FILE", ".tensor_config.key")
    for name in (
        "LOOKIN_CONFIG_KEY",
        "LOOKIN_CONFIG_KEY_FILE",
        "TENSOR_CONFIG_KEY",
        "TENSOR_CONFIG_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


# ------------------------------------------------------------------ getenv


def test_getenv_prefers_the_new_name(monkeypatch):
    monkeypatch.setenv("LOOKIN_X", "new")
    monkeypatch.setenv("TENSOR_X", "old")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getenv("LOOKIN_X", "TENSOR_X") == "new"


def test_getenv_falls_back_to_a_legacy_name_with_a_warning(monkeypatch):
    monkeypatch.delenv("LOOKIN_X", raising=False)
    monkeypatch.delenv("TENSOR_SERVE_X", raising=False)
    monkeypatch.setenv("TENSOR_X", "old")
    with pytest.warns(FutureWarning, match="TENSOR_X is deprecated.*set LOOKIN_X"):
        assert getenv("LOOKIN_X", "TENSOR_SERVE_X", "TENSOR_X") == "old"


def test_getenv_returns_the_default_when_nothing_is_set(monkeypatch):
    for name in ("LOOKIN_X", "TENSOR_X"):
        monkeypatch.delenv(name, raising=False)
    assert getenv("LOOKIN_X", "TENSOR_X", default="d") == "d"


# ----------------------------------------------------------------- key file


def test_new_installs_write_the_lookin_key_file(isolated_config):
    cfg.set_config_value("ai_api_key", "sk-new")

    assert (isolated_config / ".lookin_config.key").exists()
    assert not (isolated_config / ".tensor_config.key").exists()
    assert cfg.get_config_value("ai_api_key") == "sk-new"


def test_secrets_saved_with_only_the_legacy_key_file_still_decrypt(
    isolated_config, monkeypatch
):
    # Save as Tensor Serve did: the key lands in .tensor_config.key.
    monkeypatch.setattr(cfg, "SECRET_KEY_FILE", ".tensor_config.key")
    cfg.set_config_value("ai_api_key", "sk-legacy-secret")
    stored = json.loads((isolated_config / "config.json").read_text())
    assert "sk-legacy-secret" not in json.dumps(stored)

    # Upgrade to LookIn: the new key file does not exist yet.
    monkeypatch.setattr(cfg, "SECRET_KEY_FILE", ".lookin_config.key")
    assert cfg.get_config_value("ai_api_key") == "sk-legacy-secret"
    # Reading must not create a fresh, mismatched key beside the old one.
    assert not (isolated_config / ".lookin_config.key").exists()


def test_the_new_key_file_wins_when_both_exist(isolated_config, monkeypatch):
    cfg.set_config_value("ai_api_key", "sk-new")  # writes .lookin_config.key
    (isolated_config / ".tensor_config.key").write_bytes(b"not-a-valid-fernet-key")

    assert cfg.get_config_value("ai_api_key") == "sk-new"


def test_legacy_key_env_var_still_decrypts(isolated_config, monkeypatch):
    monkeypatch.setenv("TENSOR_CONFIG_KEY", "passphrase")
    with pytest.warns(FutureWarning, match="TENSOR_CONFIG_KEY"):
        cfg.set_config_value("ai_api_key", "sk-env")
    monkeypatch.delenv("TENSOR_CONFIG_KEY")
    monkeypatch.setenv("LOOKIN_CONFIG_KEY", "passphrase")

    assert cfg.get_config_value("ai_api_key") == "sk-env"


# ------------------------------------------------------------------ command


def test_legacy_command_warns_on_stderr_then_runs_lookin():
    out = subprocess.run(
        [sys.executable, "-c", "import sys; sys.argv=['tensor-serve','--help'];"
         "import lookin; lookin.legacy_main()"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "'tensor-serve' command is deprecated" in out.stderr
    assert "use 'lookin'" in out.stderr
    assert "usage:" in out.stdout
    assert "deprecated" not in out.stdout
