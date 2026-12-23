"""``hermes phonon install|status|restart|uninstall`` — manage the Phonon daemon service."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable

from . import phonon_service as service
from . import cache_prune as prune

Setting = Callable[[str, Any], Any]


def prune_settings(setting: Setting) -> tuple[bool, int]:
    raw_enabled = setting("prune_caches", False)
    enabled = raw_enabled is True or str(raw_enabled).lower() == "true"
    try:
        max_age = int(setting("prune_caches_max_age_days", prune.DEFAULT_MAX_AGE_DAYS))
    except (TypeError, ValueError):
        max_age = prune.DEFAULT_MAX_AGE_DAYS
    return enabled, max_age if max_age > 0 else prune.DEFAULT_MAX_AGE_DAYS


def _report_prune(cfg, setting) -> None:
    enabled, max_age = prune_settings(setting)
    if not enabled:
        return
    report = prune.prune_caches(enabled=True, max_age_days=max_age,
                                health_check=lambda: service.health(cfg))
    for line in report.lines():
        print(line)
    if report.skipped:
        print(f"prune: skipped — {report.skipped}")


def service_config(setting: Setting) -> service.ServiceConfig:
    raw_dir = setting("service_dir", "") or ""
    return service.ServiceConfig(
        port=service.parse_port(setting("port", None)),
        service_dir=Path(raw_dir).expanduser() if raw_dir else service.DEFAULT_SERVICE_DIR,
    )


def setup_parser(subparser) -> None:
    subs = subparser.add_subparsers(dest="phonon_command")
    subs.add_parser("install", help="Build the daemon environment and start the service (idempotent)")
    subs.add_parser("status", help="Show the launchd agent or systemd unit and daemon health")
    subs.add_parser("restart", help="Restart the daemon")
    rm = subs.add_parser("uninstall", help="Stop the daemon and remove its launchd agent or systemd unit")
    rm.add_argument("--purge", action="store_true", help="Also delete the environment and downloaded weights")


def make_handler(setting: Setting | None = None):
    if setting is None:
        setting = lambda key, default=None: default  # noqa: E731

    def handler(args) -> int:
        cfg = service_config(setting)
        cmd = getattr(args, "phonon_command", None)
        try:
            if cmd == "install":
                raw_port = setting("port", None)
                if raw_port not in (None, "") and str(raw_port) != str(cfg.port):
                    print(f"warning: port setting {raw_port!r} is not a usable TCP port; using {cfg.port}")
                _report_prune(cfg, setting)  # daemon not yet started: safe to prune
                service.install(cfg)
                print("Next: hermes config set tts.provider phonon")
            elif cmd == "status":
                print(json.dumps(service.status(cfg), indent=2))
            elif cmd == "restart":
                if prune_settings(setting)[0]:
                    service.stop(cfg)  # prune only while the daemon is stopped
                    _report_prune(cfg, setting)
                service.restart(cfg)
                print(f"Restarted {cfg.label}.")
            elif cmd == "uninstall":
                service.uninstall(cfg, purge=args.purge)
                print("Removed." + (" Environment and weights deleted." if args.purge else ""))
            else:
                print("Usage: hermes phonon {install|status|restart|uninstall}")
                return 2
        except Exception as exc:
            print(f"error: {exc}")
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                print(exc.stderr.decode(errors="replace").strip())
            return 1
        return 0
    return handler
