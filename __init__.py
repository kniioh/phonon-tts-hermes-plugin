"""phonon-tts: local Phonon text-to-speech for Hermes Agent through the `ptts` Python API.

Speech inference is local (weights auto-download to the shared Hugging Face
cache on first use). Opt in per profile with ``tts.provider: phonon``.
"""

from __future__ import annotations

from types import SimpleNamespace

from hermes_sdk import CliArgument, Plugin

plugin = Plugin()


def _setting_from(services):
    def setting(key, default=None):
        value = services.settings.get(key, default=default)
        return default if value in (None, "") else value

    return setting


def _phonon_factory(services):
    from .phonon_provider import PhononTTSProvider

    return PhononTTSProvider(_setting_from(services))


plugin.speech(_phonon_factory)


def _run_phonon(services, command, purge=False):
    from .phonon_cli import make_handler

    handler = make_handler(_setting_from(services))
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = handler(SimpleNamespace(phonon_command=command, purge=purge))
    return buf.getvalue() or None, code


@plugin.cli_command("phonon install", description="Install/start the always-on phonon daemon used by tts.provider: phonon.")
def phonon_install(ctx, args):
    from hermes_sdk import CliResult

    text, code = _run_phonon(ctx.services, "install")
    return CliResult(text, code) if code else (text or None)


@plugin.cli_command("phonon status", description="Show the phonon daemon service and health.")
def phonon_status(ctx, args):
    from hermes_sdk import CliResult

    text, code = _run_phonon(ctx.services, "status")
    return CliResult(text, code) if code else (text or None)


@plugin.cli_command("phonon restart", description="Restart the phonon daemon.")
def phonon_restart(ctx, args):
    from hermes_sdk import CliResult

    text, code = _run_phonon(ctx.services, "restart")
    return CliResult(text, code) if code else (text or None)


@plugin.cli_command(
    "phonon uninstall",
    description="Stop the phonon daemon and remove its service.",
    arguments=(CliArgument("--purge", flag=True, help="Also delete the environment and downloaded weights"),),
)
def phonon_uninstall(ctx, args):
    from hermes_sdk import CliResult

    text, code = _run_phonon(ctx.services, "uninstall", purge=bool(args.get("purge")))
    return CliResult(text, code) if code else (text or None)
