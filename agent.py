"""
GPU Fabric Prototype — Worker Agent (agent.py)
==============================================

Quick Setup for Friends (Windows / macOS / Linux):
  1. Make sure Python 3.10+ is installed:
       python --version   (or python3 --version)

  2. Run directly (auto-bootstraps requests & psutil, with stdlib fallbacks):
       python agent.py
     Or one-line remote run:
       macOS / Linux        : curl -sL https://gpu-frabic-proto.onrender.com/agent.py | python3
       Windows (PowerShell) : irm https://gpu-frabic-proto.onrender.com/agent.py | python

  Optional overrides (CLI flags or environment variables):
    --machine-id alice-rtx4090            (or env MACHINE_ID=alice-rtx4090)
    --controller-url https://...          (or env CONTROLLER_URL=https://...)
    --exec-timeout 900                    (or env JOB_TIMEOUT=900 / EXEC_TIMEOUT_SECONDS=900)
    --heartbeat-interval 3                (or env HEARTBEAT_INTERVAL=3)
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib
import importlib.util
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid

REQUIRED_PACKAGES = ("requests", "psutil")


def _bootstrap_packages(packages: tuple[str, ...]) -> None:
    """Install missing worker dependencies cleanly, handling PEP 668 and missing pip."""
    try:
        missing = [pkg for pkg in packages if importlib.util.find_spec(pkg) is None]
        if not missing:
            return

        if importlib.util.find_spec("pip") is None:
            print("[bootstrap] pip not found; attempting ensurepip...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "ensurepip", "--upgrade"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=300,
            )

        base_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            *missing,
        ]
        print(f"[bootstrap] Installing missing dependencies: {', '.join(missing)}", flush=True)
        res = subprocess.run(base_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
        if res.returncode != 0:
            err_text = (res.stderr or res.stdout or "").lower()
            if "externally-managed-environment" in err_text or "pep 668" in err_text:
                print("[bootstrap] PEP 668 environment detected; retrying with --break-system-packages...", flush=True)
                res = subprocess.run(
                    [*base_cmd, "--break-system-packages"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=600,
                )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
                print(f"[warn] Dependency bootstrap failed ({detail}); using stdlib fallbacks where needed.", flush=True)

        importlib.invalidate_caches()
    except Exception as exc:
        print(f"[warn] Dependency bootstrap warning ({exc}); continuing with stdlib fallbacks.", flush=True)


_bootstrap_packages(REQUIRED_PACKAGES)

try:
    import psutil  # type: ignore
except Exception as exc:
    print(f"[warn] psutil unavailable ({exc}); using standard library host telemetry fallback.", flush=True)
    psutil = None

try:
    import requests  # type: ignore
except Exception as exc:
    print(f"[warn] requests unavailable ({exc}); using standard library urllib.request fallback.", flush=True)
    requests = None

DEFAULT_CONTROLLER_URL = "https://gpu-frabic-proto.onrender.com"
DEFAULT_HEARTBEAT_INTERVAL = 3.0
DEFAULT_EXEC_TIMEOUT = 900
DEFAULT_HTTP_TIMEOUT = 60.0
DEFAULT_RESULT_TIMEOUT = 120.0
MAX_OUTPUT_CHARS = 32_000

_CACHED_CPU_NAME: str | None = None
_CACHED_MAC_GPU_NAME: str | None = None


def sanitize_hostname(hostname: str) -> str:
    """Return a URL/ID-safe lowercase hostname slug."""
    slug = re.sub(r"[^a-z0-9-]+", "-", hostname.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return (slug[:20].strip("-")) or "worker"


def generate_machine_id() -> str:
    """Build a collision-resistant default machine_id from hostname + MAC + random suffix."""
    host_slug = sanitize_hostname(socket.gethostname())
    mac_suffix = f"{uuid.getnode() & 0xFFFF:04x}"
    rand_suffix = uuid.uuid4().hex[:4]
    return f"{host_slug}-{mac_suffix}-{rand_suffix}"


def resolve_machine_id(cli_value: str | None) -> str:
    """Resolve MACHINE_ID from CLI flag, env var, or dynamic unique default."""
    candidate = (cli_value if cli_value is not None else os.getenv("MACHINE_ID", "")).strip()
    if candidate:
        return candidate
    return generate_machine_id()


def _parse_float(raw: str) -> float | None:
    """Parse numeric nvidia-smi fields safely, returning None for N/A values."""
    cleaned = raw.strip().replace("%", "").replace("MiB", "").replace("W", "").strip()
    if not cleaned or "N/A" in cleaned.upper() or "NOT SUPPORTED" in cleaned.upper():
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def get_cpu_name() -> str:
    """Detect a readable CPU description once and cache it."""
    global _CACHED_CPU_NAME
    if _CACHED_CPU_NAME is not None:
        return _CACHED_CPU_NAME

    cpu_label = platform.processor().strip()
    if platform.system() == "Darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
            ).strip()
            if brand:
                cpu_label = brand
        except Exception:
            pass
    elif platform.system() == "Linux" and (not cpu_label or cpu_label == "x86_64"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        cpu_label = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass

    cores = os.cpu_count() or 1
    base = cpu_label or platform.machine() or "Unknown CPU"
    _CACHED_CPU_NAME = f"{base} ({cores}T)"
    return _CACHED_CPU_NAME


def _get_apple_gpu_fallback() -> str:
    """Best-effort Apple GPU label on macOS when nvidia-smi is unavailable."""
    global _CACHED_MAC_GPU_NAME
    if _CACHED_MAC_GPU_NAME is not None:
        return _CACHED_MAC_GPU_NAME

    label = "Apple Integrated GPU / CPU"
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=2,
        ).strip()
        if brand:
            label = f"{brand} (Integrated GPU)"
    except Exception:
        pass
    _CACHED_MAC_GPU_NAME = label
    return _CACHED_MAC_GPU_NAME


def get_cpu_temperature() -> float | None:
    """Read real CPU temperature via psutil sensors where supported by the OS, else None."""
    if psutil is None or not hasattr(psutil, "sensors_temperatures"):
        return None
    try:
        sensors = psutil.sensors_temperatures()
    except Exception:
        return None
    if not sensors:
        return None

    preferred = ("coretemp", "k10temp", "zenpower", "cpu_thermal", "soc_thermal", "acpitz")
    for key in preferred:
        entries = sensors.get(key) or []
        vals = [e.current for e in entries if e.current is not None and 0 < e.current < 150]
        if vals:
            return round(sum(vals) / len(vals), 1)

    for entries in sensors.values():
        vals = [e.current for e in entries if e.current is not None and 0 < e.current < 150]
        if vals:
            return round(sum(vals) / len(vals), 1)
    return None


def _get_ram_metrics() -> tuple[float, float | None, float | None]:
    """Return (ram_total_gb, ram_used_gb, ram_percent) using psutil or OS stdlib fallback."""
    if psutil is not None:
        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024**3), 1),
            round(vm.used / (1024**3), 1),
            round(vm.percent, 1),
        )

    system = platform.system()
    if system == "Linux":
        try:
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        parts = v.strip().split()
                        if parts and parts[0].isdigit():
                            meminfo[k.strip()] = int(parts[0]) * 1024
            total_b = meminfo.get("MemTotal", 0)
            avail_b = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            if total_b > 0:
                used_b = max(0, total_b - avail_b)
                return (
                    round(total_b / (1024**3), 1),
                    round(used_b / (1024**3), 1),
                    round((used_b / total_b) * 100.0, 1),
                )
        except Exception:
            pass
    elif system == "Darwin":
        try:
            total_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            )
            return (round(total_bytes / (1024**3), 1), None, None)
        except Exception:
            pass
    elif system == "Windows":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_b = stat.ullTotalPhys
                used_b = max(0, total_b - stat.ullAvailPhys)
                return (
                    round(total_b / (1024**3), 1),
                    round(used_b / (1024**3), 1),
                    round(float(stat.dwMemoryLoad), 1),
                )
        except Exception:
            pass

    return (0.0, None, None)


def _get_cpu_util() -> float | None:
    """Return live CPU utilization percentage via psutil or POSIX loadavg fallback."""
    if psutil is not None:
        return round(psutil.cpu_percent(interval=None), 1)
    if hasattr(os, "getloadavg"):
        try:
            load1 = os.getloadavg()[0]
            cores = os.cpu_count() or 1
            return min(100.0, round((load1 / cores) * 100.0, 1))
        except Exception:
            pass
    return None


def get_gpu_telemetry() -> dict:
    """Query live GPU name, VRAM, utilization, temperature, and power via nvidia-smi."""
    telemetry = {
        "gpu_name": "No NVIDIA GPU detected (CPU Only)",
        "vram_total_mb": None,
        "vram_free_mb": None,
        "vram_used_mb": None,
        "gpu_util_pct": None,
        "gpu_temp_c": None,
        "gpu_power_w": None,
    }

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()

        lines = [line.strip() for line in out.splitlines() if line.strip()]
        parsed_gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                parsed_gpus.append({
                    "name": parts[0] or "NVIDIA GPU",
                    "util": _parse_float(parts[1]),
                    "used": _parse_float(parts[2]),
                    "free": _parse_float(parts[3]),
                    "total": _parse_float(parts[4]),
                    "temp": _parse_float(parts[5]),
                    "power": _parse_float(parts[6]),
                })

        if parsed_gpus:
            gpu_name = parsed_gpus[0]["name"]
            if len(parsed_gpus) > 1:
                gpu_name = f"{len(parsed_gpus)}x {gpu_name}"

            utils = [g["util"] for g in parsed_gpus if g["util"] is not None]
            useds = [g["used"] for g in parsed_gpus if g["used"] is not None]
            frees = [g["free"] for g in parsed_gpus if g["free"] is not None]
            totals = [g["total"] for g in parsed_gpus if g["total"] is not None]
            temps = [g["temp"] for g in parsed_gpus if g["temp"] is not None]
            powers = [g["power"] for g in parsed_gpus if g["power"] is not None]

            telemetry.update({
                "gpu_name": gpu_name,
                "gpu_util_pct": round(sum(utils) / len(utils), 1) if utils else None,
                "vram_used_mb": round(sum(useds), 1) if useds else None,
                "vram_free_mb": round(sum(frees), 1) if frees else None,
                "vram_total_mb": round(sum(totals), 1) if totals else None,
                "gpu_temp_c": round(max(temps), 1) if temps else None,
                "gpu_power_w": round(sum(powers), 1) if powers else None,
            })
            return telemetry
    except Exception:
        pass

    if platform.system() == "Darwin":
        telemetry["gpu_name"] = _get_apple_gpu_fallback()

    return telemetry


def collect_heartbeat_payload(machine_id: str, busy: bool) -> dict:
    """Collect host hardware metadata and live GPU/CPU telemetry for heartbeat."""
    ram_total_gb, ram_used_gb, ram_percent = _get_ram_metrics()
    gpu = get_gpu_telemetry()
    return {
        "machine_id": machine_id,
        "agent_url": f"worker://{machine_id}",
        "os": f"{platform.system()} {platform.release()}",
        "cpu": get_cpu_name(),
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": ram_used_gb,
        "ram_percent": ram_percent,
        "cpu_util_pct": _get_cpu_util(),
        "cpu_temp_c": get_cpu_temperature(),
        "busy": busy,
        **gpu,
    }


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Prevent overly large job output from overloading controller payloads."""
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - limit
    return f"{text[:half]}\n\n... [{omitted} chars truncated] ...\n\n{text[-half:]}"


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """Forcefully terminate a timed-out subprocess and any child workers it spawned."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def execute_remote_code(code: str, timeout: int = DEFAULT_EXEC_TIMEOUT) -> tuple[str, str]:
    """
    Validate syntax with compile(..., 'exec') and run dispatched Python code
    inside an isolated temporary subprocess with a strict timeout.
    """
    if not code or not code.strip():
        return ("Failed", "No code provided to execute.")

    try:
        compile(code, "<remote_job>", "exec")
    except SyntaxError as exc:
        line_preview = (exc.text or "").rstrip("\n")
        pointer = ""
        if exc.offset and exc.offset > 0:
            pointer = " " * (exc.offset - 1) + "^"
        msg = (
            f"SyntaxError: {exc.msg} (line {exc.lineno}, column {exc.offset})\n"
            f"  {line_preview}\n"
            f"  {pointer}"
        ).rstrip()
        return ("Syntax Error", msg)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    popen_kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    try:
        with tempfile.TemporaryDirectory(prefix="gpu_fabric_job_") as tmpdir:
            script_path = os.path.join(tmpdir, "remote_job.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(code)

            proc = subprocess.Popen(
                [sys.executable, "-u", script_path],
                cwd=tmpdir,
                **popen_kwargs,
            )

            try:
                output, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _terminate_process_tree(proc)
                try:
                    partial, _ = proc.communicate(timeout=5)
                except Exception:
                    partial = ""
                partial_clean = _truncate_output((partial or "").strip())
                msg = f"[TIMEOUT] Execution exceeded {timeout}s limit and was terminated."
                if partial_clean:
                    msg += f"\n\n--- Partial Output Before Timeout ---\n{partial_clean}"
                return ("Timed Out", msg)

            cleaned = _truncate_output((output or "").strip())
            if proc.returncode == 0:
                return ("Completed", cleaned or "(Job completed with no stdout/stderr output)")
            return (
                "Failed",
                f"[Runtime Error / Exit Code {proc.returncode}]\n{cleaned}".strip(),
            )
    except Exception as exc:
        return ("Failed", f"[Agent Execution Error] {type(exc).__name__}: {exc}")


def _session_context():
    """Return a requests.Session context manager when available, else a nullcontext."""
    if requests is not None:
        return requests.Session()
    return contextlib.nullcontext(None)


def post_json_safe(
    session,
    url: str,
    payload: dict,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    retries: int = 1,
) -> dict | None:
    """Send JSON POST via requests or urllib.request without crashing the heartbeat loop."""
    for attempt in range(retries + 1):
        try:
            if session is not None:
                resp = session.post(url, json=payload, timeout=timeout)
                resp.raise_for_status()
                return resp.json()

            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except Exception as exc:
            if attempt >= retries:
                print(f"[warn] POST {url} failed: {exc}", flush=True)
            else:
                time.sleep(1.0)
    return None


def summarize_failure(output: str, fallback: str) -> str:
    """Extract the most informative single line for live job status."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return fallback
    return lines[-1][:180]


def run_job_worker(
    controller_url: str,
    machine_id: str,
    job: dict,
    exec_timeout: int,
    busy_event: threading.Event,
) -> None:
    """Execute one dispatched job in a worker thread and report status/result."""
    job_id = job["job_id"]
    code = job.get("code", "")
    status_url = f"{controller_url}/api/v1/job-status"
    result_url = f"{controller_url}/api/v1/job-result"

    try:
        with _session_context() as session:
            print(f"[job #{job_id}] Starting execution (timeout={exec_timeout}s)...", flush=True)
            post_json_safe(
                session,
                status_url,
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "status": "Running",
                    "progress_note": f"Executing on {machine_id} (timeout {exec_timeout}s)...",
                },
                timeout=DEFAULT_HTTP_TIMEOUT,
                retries=2,
            )

            status, output = execute_remote_code(code, timeout=exec_timeout)
            if status == "Completed":
                note = "Execution finished successfully"
            elif status == "Timed Out":
                note = f"Killed after exceeding {exec_timeout}s timeout"
            elif status == "Syntax Error":
                note = summarize_failure(output, "Syntax error in dispatched code")
            else:
                note = summarize_failure(output, "Runtime error during execution")

            print(f"[job #{job_id}] {status}: {note}", flush=True)

            post_json_safe(
                session,
                status_url,
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "status": status,
                    "progress_note": note,
                },
                timeout=DEFAULT_HTTP_TIMEOUT,
                retries=2,
            )
            post_json_safe(
                session,
                result_url,
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "code": code,
                    "status": status,
                    "output": output,
                },
                timeout=DEFAULT_RESULT_TIMEOUT,
                retries=3,
            )
    except Exception as exc:
        print(f"[job #{job_id}] Unexpected worker error: {exc}", flush=True)
        with _session_context() as err_session:
            post_json_safe(
                err_session,
                result_url,
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "code": code,
                    "status": "Failed",
                    "output": f"[Worker Error] {type(exc).__name__}: {exc}",
                },
                timeout=DEFAULT_RESULT_TIMEOUT,
                retries=2,
            )
    finally:
        busy_event.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU Fabric Prototype Worker Agent")
    parser.add_argument(
        "--controller-url",
        default=os.getenv("CONTROLLER_URL") or DEFAULT_CONTROLLER_URL,
        help=f"Controller base URL (default: {DEFAULT_CONTROLLER_URL})",
    )
    parser.add_argument(
        "--machine-id",
        default=None,
        help="Explicit worker machine_id (overrides MACHINE_ID env var and auto-generated ID)",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=float(os.getenv("HEARTBEAT_INTERVAL") or str(DEFAULT_HEARTBEAT_INTERVAL)),
        help=f"Seconds between heartbeats (default: {DEFAULT_HEARTBEAT_INTERVAL})",
    )
    parser.add_argument(
        "--exec-timeout",
        type=int,
        default=int(
            os.getenv("JOB_TIMEOUT")
            or os.getenv("EXEC_TIMEOUT_SECONDS")
            or str(DEFAULT_EXEC_TIMEOUT)
        ),
        help=f"Max seconds per remote job (default: {DEFAULT_EXEC_TIMEOUT}; env: JOB_TIMEOUT)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    controller_url = args.controller_url.strip().rstrip("/")
    machine_id = resolve_machine_id(args.machine_id)
    heartbeat_interval = max(1.0, args.heartbeat_interval)
    exec_timeout = max(1, args.exec_timeout)

    if psutil is not None:
        psutil.cpu_percent(interval=None)

    heartbeat_url = f"{controller_url}/api/v1/heartbeat"
    print("GPU Fabric Worker starting")
    print(f"  Machine ID         : {machine_id}")
    print(f"  Controller URL     : {heartbeat_url}")
    print(f"  Heartbeat Interval : {heartbeat_interval}s")
    print(f"  Exec Timeout       : {exec_timeout}s")

    busy_event = threading.Event()
    job_thread: threading.Thread | None = None

    with _session_context() as session:
        try:
            while True:
                is_busy = busy_event.is_set() and job_thread is not None and job_thread.is_alive()
                if busy_event.is_set() and not is_busy:
                    busy_event.clear()

                payload = collect_heartbeat_payload(machine_id, busy=is_busy)
                resp_data = post_json_safe(
                    session,
                    heartbeat_url,
                    payload,
                    timeout=DEFAULT_HTTP_TIMEOUT,
                    retries=0,
                )

                if resp_data and isinstance(resp_data.get("job"), dict) and not busy_event.is_set():
                    job = resp_data["job"]
                    busy_event.set()
                    job_thread = threading.Thread(
                        target=run_job_worker,
                        args=(controller_url, machine_id, job, exec_timeout, busy_event),
                        daemon=True,
                    )
                    job_thread.start()

                time.sleep(heartbeat_interval)
        except KeyboardInterrupt:
            print("\nWorker shutting down cleanly.")


if __name__ == "__main__":
    main()
