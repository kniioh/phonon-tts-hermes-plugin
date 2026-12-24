"""Test bootstrap for phonon-tts (mirrors the kokoro-tts plugin's pattern).

The plugin uses relative imports because Hermes loads the plugin directory as a package.
Tests load it the same way, under the package name ``phonon_tts``. ``agent.tts_provider``
comes from a Hermes checkout when one is importable (``HERMES_AGENT_REPO``, default
``~/.hermes/hermes-agent``); otherwise a minimal stand-in with the same base-class contract
is used. No live ptts runs and no network in unit tests.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HERMES_AGENT_REPO = Path(os.environ.get("HERMES_AGENT_REPO") or Path.home() / ".hermes" / "hermes-agent").expanduser()

collect_ignore = ["__init__.py", "phonon_provider.py"]


def _ensure_tts_provider_base() -> None:
    if HERMES_AGENT_REPO.is_dir() and str(HERMES_AGENT_REPO) not in sys.path:
        sys.path.append(str(HERMES_AGENT_REPO))
    try:
        import hermes_sdk.providers  # noqa: F401
        return
    except Exception:
        pass
    try:
        import agent.tts_provider  # noqa: F401
        return
    except Exception:
        for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
            del sys.modules[name]
        for name in [m for m in sys.modules if m == "hermes_sdk" or m.startswith("hermes_sdk.")]:
            del sys.modules[name]
    stub_pkg = types.ModuleType("agent")
    stub_pkg.__path__ = []
    stub = types.ModuleType("agent.tts_provider")

    class TTSProvider:  # same surface the plugin relies on
        streams_pcm = False
        stream_sample_rate = None

        def list_voices(self):
            return []

        def default_voice(self):
            return None

        def warm(self):
            pass

        def release(self):
            pass

    stub.TTSProvider = TTSProvider
    sys.modules["agent"] = stub_pkg
    sys.modules["agent.tts_provider"] = stub
    sdk_pkg = types.ModuleType("hermes_sdk")
    sdk_pkg.__path__ = []

    class _PluginStub:
        def speech(self, factory): pass
        def cli_command(self, *a, **k):
            def deco(fn): return fn
            return deco

    sdk_pkg.Plugin = _PluginStub
    sdk_pkg.CliArgument = object
    sdk_providers = types.ModuleType("hermes_sdk.providers")
    sdk_providers.TTSProvider = TTSProvider
    sdk_pkg.providers = sdk_providers
    sys.modules["hermes_sdk"] = sdk_pkg
    sys.modules["hermes_sdk.providers"] = sdk_providers


def _load_plugin_package() -> None:
    if "phonon_tts" in sys.modules:
        return
    spec = importlib.util.spec_from_file_location("phonon_tts", REPO_ROOT / "__init__.py",
                                                  submodule_search_locations=[str(REPO_ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["phonon_tts"] = module
    spec.loader.exec_module(module)


_ensure_tts_provider_base()
_load_plugin_package()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
