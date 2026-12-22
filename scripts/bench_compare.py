#!/usr/bin/env python3
"""End-to-end sequential comparison of the old sibling recipe and this recipe.

By default it drives Irori: it stops both setups, starts one setup at a time
through the Irori hub API, runs a reproducible quality/performance suite, and
saves all outputs, logs, HTTP snapshots, and a manifest under a fresh run
directory. The hub owns the capture proxy, so both setups can expose the same
Irori port sequentially.

A `--manager direct` mode is retained for hosts without Irori; it invokes the
repositories' start.sh/stop.sh directly on distinct loopback ports. Only one
stack can run on the four Sparks at a time in either mode.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OLD_DIR = REPO_ROOT.parent / "DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark"
DEFAULT_NEW_DIR = REPO_ROOT
DEFAULT_SECTIONS = "ruler,structured,long_degen,thinking,logprobs"
DEFAULT_DEPTHS = "4096,16384,65536,131072,262144,524288,768000"
DEFAULT_IRORI_URL = os.environ.get("IRORI_URL", "http://10.0.10.9:3947")


class Failure(Exception):
    """An orchestration failure that should stop the run."""


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(str(value))))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_secret(path: Path, label: str) -> str:
    if not path.is_file():
        raise Failure(f"{label} key file is missing or unreadable: {path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise Failure(f"{label} key file is empty: {path}")
    return value


def http_get(url: str, timeout: float = 5.0) -> tuple[int | None, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:
            body = str(exc)
        return exc.code, body
    except Exception as exc:  # connection refused, timeout, etc.
        return None, str(exc)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


class IroriClient:
    """Small unauthenticated client for the Irori hub setup API."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _request(self, method: str, path: str, timeout: float = 20.0) -> dict:
        url = self.base_url + path
        headers = {"Accept": "application/json"}
        token = os.environ.get("IRORI_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                body = str(exc)
            raise Failure(f"Irori {method} {path} failed: HTTP {exc.code}: {body}")
        except Exception as exc:
            raise Failure(f"Irori {method} {path} failed: {exc}")

    def list_setups(self) -> list[dict]:
        data = self._request("GET", "/api/v1/setups")
        setups = data.get("setups")
        if not isinstance(setups, list):
            raise Failure("Irori returned a malformed setups payload")
        return setups

    def get_setup(self, setup_id: str) -> dict:
        data = self._request("GET", f"/api/v1/setups/{urllib.parse.quote(setup_id)}")
        setup = data.get("setup")
        if not isinstance(setup, dict):
            raise Failure(f"Irori returned a malformed setup payload for {setup_id}")
        return setup

    def start_setup(self, setup_id: str) -> None:
        self._request("POST", f"/api/v1/setups/{urllib.parse.quote(setup_id)}/start")

    def stop_setup(self, setup_id: str) -> None:
        self._request("POST", f"/api/v1/setups/{urllib.parse.quote(setup_id)}/stop")


def health_ok(recipe: "Recipe") -> bool:
    status, _ = http_get(recipe.root_url + "/health", timeout=3.0)
    return status == 200


def wait_healthy(recipe: "Recipe", timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if health_ok(recipe):
            return True
        time.sleep(2.0)
    return health_ok(recipe)


def wait_stopped(recipe: "Recipe", timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not health_ok(recipe) and not port_in_use(recipe.port):
            return True
        time.sleep(1.0)
    return not health_ok(recipe) and not port_in_use(recipe.port)


def redact_command(cmd: list[str], secrets: list[str]) -> list[str]:
    redacted = []
    for arg in cmd:
        value = arg
        for secret in secrets:
            if secret and secret in value:
                value = value.replace(secret, "<redacted>")
        redacted.append(value)
    return redacted


def tail(path: Path, lines: int = 24) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def git_head(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
    except Exception:
        return None


class Recipe:
    def __init__(
        self,
        label: str,
        directory: Path,
        port: int,
        key_file: Path,
        fleet: Path,
        start_env: dict[str, str],
    ) -> None:
        self.label = label
        self.directory = directory
        self.port = port
        self.key_file = key_file
        self.fleet = fleet
        self.start_env = start_env
        self.root_url = f"http://127.0.0.1:{port}"
        self.base_url = f"{self.root_url}/v1"
        self.start_script = directory / "start.sh"
        self.stop_script = directory / "stop.sh"
        self.setup_id: str | None = None
        self.setup_name: str | None = None
        self.setup: dict | None = None

    def set_port(self, port: int) -> None:
        self.port = int(port)
        self.root_url = f"http://127.0.0.1:{self.port}"
        self.base_url = f"{self.root_url}/v1"


class Runner:
    def __init__(self, args: argparse.Namespace, run_dir: Path, recipes: dict[str, Recipe]) -> None:
        self.args = args
        self.run_dir = run_dir
        self.recipes = recipes
        self.irori = IroriClient(args.irori_url) if args.manager == "irori" else None
        self.manifest_path = run_dir / "manifest.json"
        self.manifest: dict = {
            "created_at": utc_now(),
            "argv": sys.argv,
            "run_dir": str(run_dir),
            "targets": args.targets,
            "model": args.model,
            "config": {
                "manager": args.manager,
                "attach": args.attach,
                "irori_url": args.irori_url if args.manager == "irori" else None,
                "sections": args.sections,
                "prefill_depths": args.depths,
                "edit_thinking": args.edit_thinking,
                "edit_tasks": args.edit_tasks,
                "edit_repeats": args.edit_repeats,
                "edit_temperature": args.edit_temperature,
                "include_torture": args.include_torture,
                "skip_kl": args.skip_kl,
                "skip_full": args.skip_full,
                "skip_edit": args.skip_edit,
                "skip_prefill": args.skip_prefill,
                "old_port": args.old_port,
                "new_port": args.new_port,
            },
            "recipes": {
                label: {
                    "directory": str(recipe.directory),
                    "port": recipe.port,
                    "base_url": recipe.base_url,
                    "key_file": str(recipe.key_file),
                    "fleet": str(recipe.fleet),
                    "setup_id": recipe.setup_id,
                    "setup_name": recipe.setup_name,
                    "git_head": git_head(recipe.directory),
                }
                for label, recipe in recipes.items()
            },
            "steps": [],
            "failures": [],
            "results": {},
        }
        run_dir.mkdir(parents=True, exist_ok=False)
        self.save_manifest()

    def save_manifest(self) -> None:
        self.manifest["updated_at"] = utc_now()
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2) + "\n", encoding="utf-8")

    def secret_values(self) -> list[str]:
        values: list[str] = []
        for recipe in self.recipes.values():
            try:
                values.append(read_secret(recipe.key_file, recipe.label))
            except Failure:
                pass
        return values

    def note_failure(self, recipe: str, step: str, message: str) -> None:
        entry = {"target": recipe, "step": step, "message": message}
        self.manifest["failures"].append(entry)
        self.save_manifest()
        print(f"[{recipe}] FAIL: {step}: {message}", flush=True)

    def add_action_step(
        self,
        recipe_label: str,
        step: str,
        detail: str,
        started: float,
        returncode: int = 0,
    ) -> None:
        self.manifest["steps"].append(
            {
                "target": recipe_label,
                "step": step,
                "action": detail,
                "returncode": returncode,
                "duration_s": round(time.monotonic() - started, 3),
            }
        )
        self.save_manifest()

    def update_recipe_from_setup(self, recipe: Recipe, setup: dict) -> None:
        recipe.setup = setup
        if setup.get("id"):
            recipe.setup_id = str(setup["id"])
        if setup.get("name"):
            recipe.setup_name = str(setup["name"])
        if setup.get("port"):
            recipe.set_port(int(setup["port"]))

    def stop_irori_recipe(self, recipe: Recipe) -> None:
        if self.irori is None or recipe.setup_id is None:
            raise Failure(f"{recipe.label}: Irori setup was not resolved")
        setup = self.irori.get_setup(recipe.setup_id)
        self.update_recipe_from_setup(recipe, setup)
        status = setup.get("status")
        if status in ("stopped", "failed"):
            print(f"[{recipe.label}] Irori stop: already {status}", flush=True)
            return
        started = time.monotonic()
        print(
            f"[{recipe.label}] Irori stop: {recipe.setup_name} ({recipe.setup_id}) status={status}",
            flush=True,
        )
        if status in ("running", "starting"):
            self.irori.stop_setup(recipe.setup_id)
        deadline = time.monotonic() + self.args.stop_timeout
        last = None
        while time.monotonic() < deadline:
            setup = self.irori.get_setup(recipe.setup_id)
            self.update_recipe_from_setup(recipe, setup)
            status = setup.get("status")
            health = setup.get("health")
            if (status, health) != last:
                print(
                    f"[{recipe.label}] Irori stop: status={status} health={health}",
                    flush=True,
                )
                last = (status, health)
            if status == "stopped":
                self.add_action_step(
                    recipe.label,
                    "stop",
                    f"POST {self.args.irori_url}/api/v1/setups/{recipe.setup_id}/stop",
                    started,
                )
                return
            if status == "failed":
                raise Failure(
                    f"{recipe.label} Irori stop failed: {setup.get('lastError') or 'unknown error'}"
                )
            time.sleep(2)
        raise Failure(
            f"{recipe.label} Irori stop timed out after {self.args.stop_timeout}s "
            f"(last status={status}, health={setup.get('health')})"
        )

    def start_irori_recipe(self, recipe: Recipe) -> None:
        if self.irori is None or recipe.setup_id is None:
            raise Failure(f"{recipe.label}: Irori setup was not resolved")
        setup = self.irori.get_setup(recipe.setup_id)
        self.update_recipe_from_setup(recipe, setup)
        status = setup.get("status")
        if status in ("running", "starting", "stopping"):
            raise Failure(
                f"{recipe.label} Irori setup is already {status}; refusing to double-start"
            )
        started = time.monotonic()
        print(
            f"[{recipe.label}] Irori start: {recipe.setup_name} ({recipe.setup_id}) "
            f"port={recipe.port}",
            flush=True,
        )
        self.irori.start_setup(recipe.setup_id)
        deadline = time.monotonic() + self.args.start_timeout
        last = None
        while time.monotonic() < deadline:
            setup = self.irori.get_setup(recipe.setup_id)
            self.update_recipe_from_setup(recipe, setup)
            status = setup.get("status")
            health = setup.get("health")
            if (status, health) != last:
                print(
                    f"[{recipe.label}] Irori start: status={status} health={health}",
                    flush=True,
                )
                last = (status, health)
            if status == "running" and health == "healthy":
                if not wait_healthy(recipe, timeout=15.0):
                    raise Failure(
                        f"{recipe.label} Irori reports healthy but {recipe.root_url}/health is not 200"
                    )
                self.add_action_step(
                    recipe.label,
                    "start",
                    f"POST {self.args.irori_url}/api/v1/setups/{recipe.setup_id}/start",
                    started,
                )
                return
            if status == "failed":
                raise Failure(
                    f"{recipe.label} Irori start failed: {setup.get('lastError') or 'unknown error'}"
                )
            if health in ("foreign", "timeout"):
                raise Failure(
                    f"{recipe.label} Irori start failed: health={health}: "
                    f"{setup.get('lastError') or 'no error detail'}"
                )
            time.sleep(2)
        raise Failure(
            f"{recipe.label} Irori start timed out after {self.args.start_timeout}s "
            f"(last status={status}, health={setup.get('health')})"
        )

    def run_command(
        self,
        recipe_label: str,
        step: str,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        log_path: Path,
        timeout: float,
    ) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        redacted = redact_command(cmd, self.secret_values())
        print(
            f"[{recipe_label}] {step}: {' '.join(shlex.quote(x) for x in redacted)}",
            flush=True,
        )
        started = time.monotonic()
        timed_out = False
        rc = 0
        with log_path.open("w", encoding="utf-8") as log:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = 124
                timed_out = True
                log.write(f"\n[bench_compare] timed out after {timeout}s\n")
        elapsed = round(time.monotonic() - started, 3)
        entry = {
            "target": recipe_label,
            "step": step,
            "cmd": redacted,
            "cwd": str(cwd),
            "log": str(log_path),
            "returncode": rc,
            "duration_s": elapsed,
            "timeout_s": timeout,
            "timed_out": timed_out,
        }
        self.manifest["steps"].append(entry)
        self.save_manifest()
        if rc != 0:
            print(f"[{recipe_label}] {step}: rc={rc}; log={log_path}", flush=True)
            detail = tail(log_path)
            if detail:
                print(detail, flush=True)
        return rc

    def snapshot(self, recipe: Recipe, filename: str, endpoint: str) -> None:
        status, body = http_get(recipe.root_url + endpoint, timeout=10.0)
        path = self.run_dir / recipe.label / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"url: {recipe.root_url}{endpoint}\nstatus: {status}\n\n{body}\n",
            encoding="utf-8",
        )

    def stop_recipe(self, recipe: Recipe) -> None:
        if self.args.manager == "irori":
            self.stop_irori_recipe(recipe)
            return
        if not health_ok(recipe) and not port_in_use(recipe.port):
            print(f"[{recipe.label}] stop: not running", flush=True)
            return
        env = os.environ.copy()
        if recipe.label == "new":
            env["FLEET"] = str(recipe.fleet)
        rc = self.run_command(
            recipe.label,
            "stop",
            ["bash", str(recipe.stop_script)],
            cwd=recipe.directory,
            env=env,
            log_path=self.run_dir / recipe.label / "service" / "stop.log",
            timeout=self.args.stop_timeout,
        )
        if not wait_stopped(recipe, timeout=30.0):
            raise Failure(
                f"{recipe.label} did not stop on {recipe.root_url} (stop rc={rc})"
            )
        if rc != 0:
            print(
                f"[{recipe.label}] stop returned rc={rc}; endpoint is down, continuing",
                flush=True,
            )

    def stop_all(self) -> None:
        # New first, then old; both are stopped even when only one target is run.
        for label in ("new", "old"):
            self.stop_recipe(self.recipes[label])

    def start_recipe(self, recipe: Recipe) -> None:
        if self.args.manager == "irori":
            self.start_irori_recipe(recipe)
            return
        if health_ok(recipe) or port_in_use(recipe.port):
            raise Failure(
                f"{recipe.label} is already listening on {recipe.root_url}; refusing to double-start"
            )
        env = os.environ.copy()
        env.update(recipe.start_env)
        env["PORT"] = str(recipe.port)
        env["MODEL_RELEASE"] = "1214"
        if recipe.label == "old":
            env["API_KEY_FILE"] = str(recipe.key_file)
            env["FLEET_CONF"] = str(recipe.fleet)
        else:
            env["FLEET"] = str(recipe.fleet)
            env["DSGB10_KEY_FILE"] = str(recipe.key_file)
        rc = self.run_command(
            recipe.label,
            "start",
            ["bash", str(recipe.start_script)],
            cwd=recipe.directory,
            env=env,
            log_path=self.run_dir / recipe.label / "service" / "start.log",
            timeout=self.args.start_timeout,
        )
        if rc != 0:
            raise Failure(f"{recipe.label} start failed with rc={rc}")
        if not wait_healthy(recipe, timeout=self.args.start_timeout):
            raise Failure(
                f"{recipe.label} did not become healthy at {recipe.root_url}/health"
            )

    def env_for_bench(self, recipe: Recipe) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            {
                "DSGB10_URL": recipe.base_url + "/chat/completions",
                "DSGB10_MODEL": self.args.model,
                "DSGB10_KEY_FILE": str(recipe.key_file),
                "FLEET": str(recipe.fleet),
            }
        )
        return env

    def run_benchmarks(self, recipe: Recipe, old_gold: Path | None, old_full: Path | None) -> None:
        out_dir = self.run_dir / recipe.label
        out_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot(recipe, "health-before.txt", "/health")
        self.snapshot(recipe, "metrics-before.txt", "/metrics")
        key = read_secret(recipe.key_file, recipe.label)
        bench_failures: list[str] = []

        def record_failure(step: str, rc: int) -> None:
            bench_failures.append(f"{step} rc={rc}")
            self.note_failure(recipe.label, step, f"benchmark returned rc={rc}")

        if not self.args.skip_kl:
            kl_record = out_dir / "kl-gold.json"
            rc = self.run_command(
                recipe.label,
                "kl-record",
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "kl_parity_gate.py"),
                    "record",
                    "--url",
                    recipe.base_url,
                    "--model",
                    self.args.model,
                    "--api-key",
                    key,
                    "--out",
                    str(kl_record),
                ],
                cwd=REPO_ROOT,
                env=os.environ.copy(),
                log_path=out_dir / "kl-record.log",
                timeout=self.args.bench_timeout,
            )
            if rc != 0:
                record_failure("kl-record", rc)
            elif recipe.label == "new" and old_gold is not None and old_gold.is_file():
                rc = self.run_command(
                    recipe.label,
                    "kl-compare",
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "kl_parity_gate.py"),
                        "compare",
                        "--url",
                        recipe.base_url,
                        "--model",
                        self.args.model,
                        "--api-key",
                        key,
                        "--gold",
                        str(old_gold),
                        "--out",
                        str(out_dir / "kl-vs-old.json"),
                    ],
                    cwd=REPO_ROOT,
                    env=os.environ.copy(),
                    log_path=out_dir / "kl-compare.log",
                    timeout=self.args.bench_timeout,
                )
                if rc != 0:
                    record_failure("kl-compare", rc)

        if not self.args.skip_full:
            full_out = out_dir / "full-bench.json"
            cmd = [
                sys.executable,
                str(self.recipes["old"].directory / "bench" / "full_bench.py"),
                "--out",
                str(full_out),
                "--sections",
                self.args.sections,
            ]
            if (
                recipe.label == "new"
                and old_full is not None
                and old_full.is_file()
                and "logprobs" in self.args.sections.split(",")
            ):
                cmd.extend(["--compare-kl-ref", str(old_full)])
            rc = self.run_command(
                recipe.label,
                "full-bench",
                cmd,
                cwd=self.recipes["old"].directory,
                env=self.env_for_bench(recipe),
                log_path=out_dir / "full-bench.log",
                timeout=self.args.bench_timeout,
            )
            if rc != 0:
                record_failure("full-bench", rc)

        if not self.args.skip_edit:
            edit_dir = out_dir / "edit"
            cmd = [
                sys.executable,
                str(self.recipes["old"].directory / "ds41f-4xgx10-switchless" / "bench" / "bench.py"),
                "--url",
                recipe.base_url,
                "--key-file",
                str(recipe.key_file),
                "--model",
                self.args.model,
                "--modes",
                "edit",
                "--edit-out",
                str(edit_dir),
                "--edit-thinking",
                self.args.edit_thinking,
                "--edit-temperature",
                self.args.edit_temperature,
                "--edit-tasks",
                self.args.edit_tasks,
                "--out",
                str(out_dir / "bench.json"),
            ]
            if self.args.edit_repeats is not None:
                cmd.extend(["--edit-repeats", str(self.args.edit_repeats)])
            if self.args.edit_spec:
                cmd.extend(["--edit-spec", str(expand_path(self.args.edit_spec))])
            if self.args.edit_repo:
                cmd.extend(["--edit-repo", str(expand_path(self.args.edit_repo))])
            rc = self.run_command(
                recipe.label,
                "edit",
                cmd,
                cwd=self.recipes["old"].directory / "ds41f-4xgx10-switchless",
                env=os.environ.copy(),
                log_path=out_dir / "edit.log",
                timeout=self.args.bench_timeout,
            )
            if rc != 0:
                record_failure("edit", rc)

        if not self.args.skip_prefill:
            rc = self.run_command(
                recipe.label,
                "prefill",
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "prefill_sweep.py"),
                    "--url",
                    recipe.base_url,
                    "--model",
                    self.args.model,
                    "--api-key",
                    key,
                    "--depths",
                    self.args.depths,
                    "--max-tokens",
                    str(self.args.prefill_max_tokens),
                    "--out",
                    str(out_dir / "prefill.json"),
                ],
                cwd=REPO_ROOT,
                env=os.environ.copy(),
                log_path=out_dir / "prefill.log",
                timeout=self.args.bench_timeout,
            )
            if rc != 0:
                record_failure("prefill", rc)

        if self.args.include_torture:
            rc = self.run_command(
                recipe.label,
                "torture-phase-a",
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "torture_swarm_10k_w2.py"),
                    "--base-url",
                    recipe.root_url,
                    "--api-key",
                    key,
                    "--model",
                    self.args.model,
                    "--max-slots",
                    "10",
                    "--phase-a-only",
                    "--ugly-concurrencies",
                    "2,5,10",
                    "--max-ctx-tier",
                    "128k",
                    "--timeout",
                    "600",
                    "--out",
                    str(out_dir / "torture-phase-a.json"),
                ],
                cwd=REPO_ROOT,
                env=os.environ.copy(),
                log_path=out_dir / "torture-phase-a.log",
                timeout=self.args.bench_timeout,
            )
            if rc != 0:
                record_failure("torture-phase-a", rc)

        self.snapshot(recipe, "health-after.txt", "/health")
        self.snapshot(recipe, "metrics-after.txt", "/metrics")
        self.manifest["results"][recipe.label] = {
            "dir": str(out_dir),
            "bench_failures": bench_failures,
            "completed_at": utc_now(),
        }
        self.save_manifest()


def build_recipes(args: argparse.Namespace) -> dict[str, Recipe]:
    old_dir = expand_path(args.old_dir)
    new_dir = expand_path(args.new_dir)
    old_key = expand_path(args.old_key_file)
    new_key = expand_path(args.new_key_file)
    old_fleet = expand_path(args.old_fleet) if args.old_fleet else old_dir / "fleet.conf"
    if args.new_fleet:
        new_fleet = expand_path(args.new_fleet)
    else:
        default_new_fleet = Path.home() / "ds1214" / "fleet.conf"
        new_fleet = default_new_fleet if default_new_fleet.is_file() else new_dir / "fleet.conf"

    old = Recipe(
        "old",
        old_dir,
        args.old_port,
        old_key,
        old_fleet,
        {"PORT": str(args.old_port)},
    )
    new = Recipe(
        "new",
        new_dir,
        args.new_port,
        new_key,
        new_fleet,
        {"PORT": str(args.new_port)},
    )
    return {"old": old, "new": new}


def resolve_irori_setups(args: argparse.Namespace, recipes: dict[str, Recipe]) -> None:
    client = IroriClient(args.irori_url)
    setups = client.list_setups()
    for label, selector in (("old", args.old_setup), ("new", args.new_setup)):
        recipe = recipes[label]
        if selector:
            matches = [
                setup
                for setup in setups
                if selector in (setup.get("id"), setup.get("name"))
            ]
            criterion = f"selector {selector!r}"
        else:
            target = (recipe.directory / "start.sh").resolve()
            matches = []
            for setup in setups:
                script_start = setup.get("scriptStart")
                if not isinstance(script_start, str):
                    continue
                try:
                    if Path(script_start).expanduser().resolve() == target:
                        matches.append(setup)
                except OSError:
                    continue
            criterion = f"scriptStart={target}"
        if len(matches) != 1:
            available = ", ".join(
                f"{setup.get('name')} [{setup.get('id')}]" for setup in setups
            )
            raise Failure(
                f"could not uniquely resolve Irori setup for {label} ({criterion}); "
                f"available: {available or '<none>'}"
            )
        setup = matches[0]
        setup_id = setup.get("id")
        port = setup.get("port")
        if not setup_id or not port:
            raise Failure(f"Irori setup for {label} has no id or port: {setup}")
        recipe.setup = setup
        recipe.setup_id = str(setup_id)
        recipe.setup_name = str(setup.get("name") or setup_id)
        recipe.set_port(int(port))
        if setup.get("apiKeySet") is False:
            print(
                f"[{label}] WARNING: Irori setup '{recipe.setup_name}' has apiKeySet=false; "
                "set its bearer token in Irori if Irori's own probe/benchmarks need auth",
                flush=True,
            )
        print(
            f"[{label}] Irori setup: {recipe.setup_name} ({recipe.setup_id}) "
            f"port={recipe.port} status={setup.get('status')}",
            flush=True,
        )


def validate(args: argparse.Namespace, recipes: dict[str, Recipe]) -> None:
    targets = args.targets
    for label in targets:
        recipe = recipes[label]
        if not recipe.directory.is_dir():
            raise Failure(f"{label} directory does not exist: {recipe.directory}")
        for script in (recipe.start_script, recipe.stop_script):
            if not script.is_file():
                raise Failure(f"{label} script missing: {script}")
        read_secret(recipe.key_file, label)
        if label == "old" and not recipe.fleet.is_file():
            raise Failure(f"old fleet missing: {recipe.fleet}")
        if label == "new" and not recipe.fleet.is_file():
            raise Failure(
                f"new fleet missing: {recipe.fleet} "
                "(use --new-fleet or prepare ~/ds1214/fleet.conf)"
            )
        if args.manager == "direct" and args.old_port == args.new_port:
            raise Failure("old and new ports must differ")
    bench_dir = recipes["old"].directory / "bench"
    if not (bench_dir / "full_bench.py").is_file():
        raise Failure(f"old benchmark harness missing: {bench_dir / 'full_bench.py'}")
    edit_bench = (
        recipes["old"].directory / "ds41f-4xgx10-switchless" / "bench" / "bench.py"
    )
    if not edit_bench.is_file():
        raise Failure(f"old edit benchmark missing: {edit_bench}")
    if args.kl_gold:
        kl_gold = expand_path(args.kl_gold)
        if not kl_gold.is_file():
            raise Failure(f"--kl-gold not found: {kl_gold}")
    if args.full_ref:
        full_ref = expand_path(args.full_ref)
        if not full_ref.is_file():
            raise Failure(f"--full-ref not found: {full_ref}")
    if args.edit_spec and not expand_path(args.edit_spec).is_file():
        raise Failure(f"--edit-spec not found: {expand_path(args.edit_spec)}")
    if args.edit_repo and not expand_path(args.edit_repo).is_dir():
        raise Failure(f"--edit-repo not found: {expand_path(args.edit_repo)}")


def dry_run(args: argparse.Namespace, recipes: dict[str, Recipe], run_dir: Path) -> int:
    print(f"DRY RUN: results would be saved under {run_dir}")
    print(f"Manager: {args.manager}")
    if args.attach:
        print("Attach mode: service lifecycle is skipped; the selected recipe must already be running")
    print(f"Targets: {', '.join(args.targets)}")
    for label in ("old", "new"):
        recipe = recipes[label]
        print(f"[{label}] dir={recipe.directory} port={recipe.port} base={recipe.base_url}")
        if args.attach:
            print(f"[{label}] lifecycle: skipped (attach)")
        elif args.manager == "irori":
            print(
                f"[{label}] Irori setup: {recipe.setup_name} ({recipe.setup_id}) "
                f"@{args.irori_url}"
            )
            print(
                f"[{label}] stop: POST {args.irori_url}/api/v1/setups/{recipe.setup_id}/stop"
            )
            print(
                f"[{label}] start: POST {args.irori_url}/api/v1/setups/{recipe.setup_id}/start"
            )
        else:
            print(f"[{label}] stop: bash {recipe.stop_script}")
            print(f"[{label}] start: PORT={recipe.port} bash {recipe.start_script}")
    for label in args.targets:
        out_dir = run_dir / label
        print(f"[{label}] results: {out_dir}")
        if not args.skip_kl:
            print(f"[{label}] kl record -> {out_dir / 'kl-gold.json'}")
        if not args.skip_full:
            print(f"[{label}] full_bench --sections {args.sections} -> {out_dir / 'full-bench.json'}")
        if not args.skip_edit:
            print(f"[{label}] edit bench -> {out_dir / 'edit'}")
        if not args.skip_prefill:
            print(f"[{label}] prefill_sweep --depths {args.depths} -> {out_dir / 'prefill.json'}")
        if args.include_torture:
            print(f"[{label}] torture phase A -> {out_dir / 'torture-phase-a.json'}")
    if args.attach:
        print("After benchmarks, leave the attached service untouched")
    elif args.leave_running != "none":
        print(f"After benchmarks, leave running: {args.leave_running}")
    else:
        print("After benchmarks, leave both stacks stopped")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stop/start old and new 1214 recipes sequentially and run the comparison suite.",
    )
    parser.add_argument("--recipe", choices=("both", "old", "new"), default="both")
    parser.add_argument(
        "--manager",
        choices=("irori", "direct"),
        default="irori",
        help="Service lifecycle manager (default: irori; direct bypasses Irori)",
    )
    parser.add_argument(
        "--attach",
        action="store_true",
        help="Do not start/stop; benchmark the already-running selected recipe (requires --recipe old|new)",
    )
    parser.add_argument("--irori-url", default=DEFAULT_IRORI_URL)
    parser.add_argument("--old-setup", default="", help="Irori setup name or id (default: match old start.sh)")
    parser.add_argument("--new-setup", default="", help="Irori setup name or id (default: match new start.sh)")
    parser.add_argument("--old-dir", default=str(DEFAULT_OLD_DIR))
    parser.add_argument("--new-dir", default=str(DEFAULT_NEW_DIR))
    parser.add_argument("--old-fleet", default="")
    parser.add_argument("--new-fleet", default="")
    parser.add_argument("--old-key-file", default="~/dsgb10-data/api-key")
    parser.add_argument("--new-key-file", default="~/.ds1214_token")
    parser.add_argument("--old-port", type=int, default=40029)
    parser.add_argument("--new-port", type=int, default=8888)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--out-root", default="~/bench-compare")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--kl-gold", default="", help="Old gold JSON for `--recipe new` when no old run is in this invocation")
    parser.add_argument("--full-ref", default="", help="Old full-bench JSON for comparing new logprobs")
    parser.add_argument("--sections", default=DEFAULT_SECTIONS)
    parser.add_argument("--depths", default=DEFAULT_DEPTHS)
    parser.add_argument("--prefill-max-tokens", type=int, default=128)
    parser.add_argument("--edit-thinking", default="off,max")
    parser.add_argument("--edit-tasks", default="all")
    parser.add_argument("--edit-repeats", type=int, default=None)
    parser.add_argument("--edit-temperature", default="0")
    parser.add_argument("--edit-spec", default="", help="Override edit_bench.json path for the edit benchmark")
    parser.add_argument("--edit-repo", default="", help="Override git checkout used by the edit benchmark")
    parser.add_argument("--skip-kl", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-edit", action="store_true")
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--include-torture", action="store_true")
    parser.add_argument("--start-timeout", type=float, default=900.0)
    parser.add_argument("--stop-timeout", type=float, default=120.0)
    parser.add_argument("--bench-timeout", type=float, default=7200.0)
    parser.add_argument(
        "--leave-running",
        choices=("none", "old", "new"),
        default="none",
        help="Stack to start again after benchmarks (default: stop everything)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.targets = ["old", "new"] if args.recipe == "both" else [args.recipe]
    if args.attach and len(args.targets) != 1:
        parser.error("--attach requires --recipe old or --recipe new")
    return args


def main() -> int:
    args = parse_args()
    recipes = build_recipes(args)
    try:
        if args.manager == "irori":
            resolve_irori_setups(args, recipes)
        validate(args, recipes)
    except Failure as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or timestamp
    run_dir = expand_path(args.out_root) / run_name
    if args.dry_run:
        return dry_run(args, recipes, run_dir)
    if run_dir.exists():
        print(f"ERROR: run directory already exists: {run_dir}", file=sys.stderr)
        return 2

    try:
        runner = Runner(args, run_dir, recipes)
    except Failure as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    old_gold = expand_path(args.kl_gold) if args.kl_gold else None
    old_full: Path | None = expand_path(args.full_ref) if args.full_ref else None
    failed = False
    active_label: str | None = None

    try:
        if args.attach:
            attached = recipes[args.targets[0]]
            if not health_ok(attached):
                raise Failure(
                    f"{attached.label} is not healthy at {attached.root_url}/health; "
                    "start it before using --attach"
                )
        else:
            runner.stop_all()
        for label in args.targets:
            recipe = recipes[label]
            # Stop both every time so a previous target cannot overlap this one.
            if args.attach:
                active_label = label
            else:
                runner.stop_all()
                runner.start_recipe(recipe)
                active_label = label
            if label == "new" and old_gold is not None and not old_gold.is_file():
                runner.note_failure("new", "kl-compare", f"old gold missing: {old_gold}")
            runner.run_benchmarks(recipe, old_gold, old_full)
            if label == "old":
                candidate = run_dir / "old" / "kl-gold.json"
                if candidate.is_file():
                    old_gold = candidate
                candidate_full = run_dir / "old" / "full-bench.json"
                if candidate_full.is_file():
                    old_full = candidate_full
            if not args.attach:
                runner.stop_all()
            active_label = None

        if args.leave_running != "none" and not args.attach:
            runner.start_recipe(recipes[args.leave_running])
            active_label = args.leave_running
            runner.manifest["leave_running"] = args.leave_running
            runner.save_manifest()
    except KeyboardInterrupt:
        failed = True
        runner.note_failure(active_label or "runner", "interrupted", "KeyboardInterrupt")
    except Failure as exc:
        failed = True
        runner.note_failure(active_label or "runner", "orchestration", str(exc))
    finally:
        if failed and not args.attach:
            try:
                runner.stop_all()
                active_label = None
            except Exception as exc:
                print(f"WARNING: cleanup stop failed: {exc}", file=sys.stderr)
        runner.manifest["finished_at"] = utc_now()
        if runner.manifest["failures"]:
            failed = True
        runner.save_manifest()

    print(f"\nResults directory: {run_dir}")
    print(f"Manifest: {runner.manifest_path}")
    if runner.manifest["failures"]:
        print("Failures:", file=sys.stderr)
        for failure in runner.manifest["failures"]:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
