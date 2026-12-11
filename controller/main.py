import html
import json
from datetime import datetime, timezone
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

app = FastAPI(title="GPU Fabric Prototype Controller")

PROVIDERS: dict[str, dict] = {}
PENDING_JOBS: list[dict] = []
ACTIVE_JOBS: dict[int, dict] = {}
COMPLETED_JOBS: list[dict] = []
JOB_COUNTER = 1
MAX_COMPLETED_HISTORY = 50

PRESETS: dict[str, dict[str, str]] = {
    "gpu_telemetry": {
        "label": "GPU Snapshot",
        "code": """import subprocess, platform, psutil

vm = psutil.virtual_memory()
print(f"Host: {platform.node()} | OS: {platform.system()} {platform.release()}")
print(f"CPU Load: {psutil.cpu_percent(interval=0.5)}% | RAM: {vm.used / (1024**3):.1f} / {vm.total / (1024**3):.1f} GB ({vm.percent}%)")

try:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    if not out:
        print("No NVIDIA GPUs reported by nvidia-smi.")
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 8:
            used_pct = (float(p[4]) / float(p[5]) * 100.0) if float(p[5]) > 0 else 0.0
            print(f"--- GPU [{p[0]}]: {p[1]} ---")
            print(f"  GPU Utilization : {p[2]} %  (Memory Controller: {p[3]} %)")
            print(f"  VRAM Used/Total : {p[4]} / {p[5]} MiB ({used_pct:.1f}%)")
            print(f"  Temperature     : {p[6]} C")
            print(f"  Power Draw      : {p[7]} W")
    try:
        extra = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,clocks.sm,power.limit", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        for line in extra.splitlines():
            ep = [x.strip() for x in line.split(",")]
            if len(ep) >= 3:
                print(f"  GPU [{ep[0]}] Clocks/Limit: SM {ep[1]} MHz | Power Limit {ep[2]} W")
    except Exception:
        pass
except Exception as e:
    print(f"nvidia-smi unavailable on this host ({e})")
""",
    },
    "max_gpu": {
        "label": "FP32 Matrix Stress",
        "code": """import subprocess, time, platform

def _fmt_smi():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    for idx, line in enumerate(out.splitlines()):
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 7:
            used_pct = (float(p[3]) / float(p[4]) * 100.0) if float(p[4]) > 0 else 0.0
            print(
                f"GPU[{idx}] {p[0]} | Util: {p[1]}% (Mem Ctrl: {p[2]}%) | "
                f"VRAM: {p[3]}/{p[4]} MiB ({used_pct:.1f}%) | Temp: {p[5]} C | Power: {p[6]} W"
            )

print(f"Node: {platform.node()}")
try:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in PyTorch")

    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"GPU: {props.name} | SMs: {props.multi_processor_count} | "
        f"Free VRAM: {free_b / (1024**2):.0f} / {total_b / (1024**2):.0f} MiB"
    )

    target_bytes = int(free_b * 0.70)
    side = int((target_bytes / (3 * 4)) ** 0.5)
    side = max(2048, (side // 256) * 256)

    a = torch.randn((side, side), device="cuda", dtype=torch.float32)
    b = torch.randn((side, side), device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()

    gflops_list = []
    for r in range(1, 6):
        t0 = time.time()
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000
        gflops = (2 * (side ** 3)) / (ms / 1000) / 1e9
        gflops_list.append(gflops)
        print(f"Round {r}/5 | Matrix {side}x{side} | {ms:.1f} ms | {gflops:.1f} GFLOPS")

    avg_gflops = sum(gflops_list) / len(gflops_list)
    print(f"Compute Avg: {avg_gflops:.1f} GFLOPS (FP32)")
    print("--- Peak GPU Telemetry ---")
    try:
        _fmt_smi()
    except Exception as smi_err:
        print(f"nvidia-smi unavailable: {smi_err}")

    del a, b, c
    torch.cuda.empty_cache()
except Exception as e:
    print(f"CUDA Stress Fallback ({e})")
    try:
        _fmt_smi()
    except Exception as smi_err:
        print(f"No NVIDIA GPU telemetry available ({smi_err})")
""",
    },
    "vram_burn": {
        "label": "VRAM Burn",
        "code": """import subprocess, time, platform

def _fmt_smi():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
    for idx, line in enumerate(out.splitlines()):
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 7:
            used_pct = (float(p[3]) / float(p[4]) * 100.0) if float(p[4]) > 0 else 0.0
            print(
                f"GPU[{idx}] {p[0]} | Util: {p[1]}% (Mem Ctrl: {p[2]}%) | "
                f"VRAM: {p[3]}/{p[4]} MiB ({used_pct:.1f}%) | Temp: {p[5]} C | Power: {p[6]} W"
            )

print(f"Node: {platform.node()} | Starting VRAM Memory Burn...")
try:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in PyTorch")

    free_b, total_b = torch.cuda.mem_get_info(0)
    alloc_bytes = int(free_b * 0.85)
    num_floats = max(1, alloc_bytes // 4)
    print(
        f"Allocating {alloc_bytes / (1024**2):.0f} MiB "
        f"of {total_b / (1024**2):.0f} MiB total VRAM..."
    )
    buf = torch.empty(num_floats, dtype=torch.float32, device="cuda")
    buf.fill_(1.0)
    torch.cuda.synchronize()
    time.sleep(2.0)
    buf.mul_(2.0)
    torch.cuda.synchronize()

    print("--- Peak VRAM Burn Telemetry ---")
    try:
        _fmt_smi()
    except Exception as smi_err:
        print(f"nvidia-smi unavailable: {smi_err}")

    del buf
    torch.cuda.empty_cache()
    print("VRAM released cleanly.")
except Exception as e:
    print(f"VRAM Burn Fallback ({e})")
    try:
        _fmt_smi()
    except Exception as smi_err:
        print(f"No NVIDIA GPU telemetry available ({smi_err})")
""",
    },
    "max_cpu": {
        "label": "CPU Stress",
        "code": """import multiprocessing as mp
import os, time, platform, psutil

def burn_core(duration_sec: float) -> int:
    end = time.time() + duration_sec
    ops = 0
    x = 1.0001
    while time.time() < end:
        for _ in range(50_000):
            x = (x * 1.000001) % 99991.0
        ops += 50_000
    return ops

if __name__ == "__main__":
    cores = os.cpu_count() or 4
    print(f"Host: {platform.node()} | Stressing all {cores} logical cores for 5s...")
    t0 = time.time()
    with mp.Pool(processes=cores) as pool:
        results = pool.map(burn_core, [5.0] * cores)
    elapsed = time.time() - t0
    total_ops = sum(results)
    mops = (total_ops / elapsed) / 1e6 if elapsed > 0 else 0.0
    vm = psutil.virtual_memory()
    print(f"Completed {total_ops:,} ops across {cores} cores in {elapsed:.2f}s ({mops:.2f} Mops/s)")
    print(f"Post-Load CPU: {psutil.cpu_percent(interval=0.5)}% | RAM: {vm.used / (1024**3):.1f} / {vm.total / (1024**3):.1f} GB ({vm.percent}%)")
""",
    },
}


class HeartbeatPayload(BaseModel):
    machine_id: str
    agent_url: str
    os: str
    cpu: str
    ram_total_gb: float
    ram_used_gb: float | None = None
    ram_percent: float | None = None
    gpu_name: str
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    vram_used_mb: float | None = None
    gpu_util_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    cpu_util_pct: float | None = None
    cpu_temp_c: float | None = None
    busy: bool = False


class JobStatusPayload(BaseModel):
    job_id: int
    machine_id: str
    status: str
    progress_note: str


class JobResultPayload(BaseModel):
    job_id: int
    machine_id: str
    code: str
    output: str
    status: str = "Completed"


def compute_heartbeat_status(last_seen_iso: str) -> tuple[int, str, str]:
    """Return (age_seconds, badge_text, state_key) from ISO last_seen timestamp."""
    try:
        seen_dt = datetime.fromisoformat(last_seen_iso)
        if seen_dt.tzinfo is None:
            seen_dt = seen_dt.replace(tzinfo=timezone.utc)
        age = max(0, int((datetime.now(timezone.utc) - seen_dt).total_seconds()))
    except Exception:
        return (9999, "Stale · unknown", "hb-stale")

    if age <= 10:
        return (age, f"Live · {age}s ago", "hb-online")
    if age <= 45:
        return (age, f"Idle · {age}s ago", "hb-idle")
    return (age, f"Stale · {age}s ago", "hb-stale")


def enrich_provider(provider: dict) -> dict:
    """Return a copy of provider dict enriched with computed heartbeat age fields."""
    age_s, label, css_cls = compute_heartbeat_status(provider.get("last_seen", ""))
    return {
        **provider,
        "heartbeat_age_sec": age_s,
        "heartbeat_label": label,
        "heartbeat_class": css_cls,
    }


def _preset_label_for_code(code: str) -> str:
    """Identify matching preset name for cleaner display in the executions table."""
    stripped = (code or "").strip()
    for info in PRESETS.values():
        if stripped == info["code"].strip():
            return info["label"]
    first_line = stripped.splitlines()[0] if stripped else "Custom Script"
    return f"Custom · {first_line[:44]}"


def _queue_job_for_machine(machine_id: str, selected_code: str) -> None:
    global JOB_COUNTER
    job = {
        "job_id": JOB_COUNTER,
        "machine_id": machine_id,
        "code": selected_code,
        "preset_label": _preset_label_for_code(selected_code),
        "status": "Queued",
        "progress_note": "Waiting for worker heartbeat...",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    JOB_COUNTER += 1
    PENDING_JOBS.append(job)
    ACTIVE_JOBS[job["job_id"]] = job


@app.post("/api/v1/heartbeat")
def heartbeat(data: HeartbeatPayload):
    PROVIDERS[data.machine_id] = {
        **data.model_dump(),
        "last_seen": datetime.now(timezone.utc).isoformat(),
    }

    job_to_send = None
    if not data.busy:
        for idx, job in enumerate(PENDING_JOBS):
            if job["machine_id"] == data.machine_id:
                job_to_send = PENDING_JOBS.pop(idx)
                job_to_send["status"] = "Dispatched"
                job_to_send["progress_note"] = "Dispatched to worker..."
                job_to_send["dispatched_at"] = datetime.now(timezone.utc).isoformat()
                ACTIVE_JOBS[job_to_send["job_id"]] = job_to_send
                break

    return {
        "status": "ok",
        "registered": data.machine_id,
        "job": job_to_send,
    }


@app.post("/api/v1/jobs")
def create_job(
    machine_id: str = Form(...),
    preset: str = Form(""),
    code: str = Form(""),
):
    selected_code = PRESETS[preset]["code"] if preset in PRESETS else code
    if not selected_code or not selected_code.strip():
        return RedirectResponse(url="/", status_code=303)

    if machine_id == "__all__":
        for target_id in list(PROVIDERS.keys()):
            _queue_job_for_machine(target_id, selected_code)
    else:
        _queue_job_for_machine(machine_id, selected_code)

    return RedirectResponse(url="/", status_code=303)


@app.post("/api/v1/job-status")
def job_status(payload: JobStatusPayload):
    if payload.job_id in ACTIVE_JOBS:
        now_iso = datetime.now(timezone.utc).isoformat()
        ACTIVE_JOBS[payload.job_id]["status"] = payload.status
        ACTIVE_JOBS[payload.job_id]["progress_note"] = payload.progress_note
        ACTIVE_JOBS[payload.job_id]["updated_at"] = now_iso
        if payload.status == "Running" and "started_at" not in ACTIVE_JOBS[payload.job_id]:
            ACTIVE_JOBS[payload.job_id]["started_at"] = now_iso
    return {"status": "ok"}


@app.post("/api/v1/job-result")
def job_result(result: JobResultPayload):
    prior = ACTIVE_JOBS.pop(result.job_id, None) or {}
    completed_dt = datetime.now(timezone.utc)
    start_iso = prior.get("started_at") or prior.get("dispatched_at") or prior.get("created_at")
    duration_sec: float | None = None
    if start_iso:
        try:
            start_dt = datetime.fromisoformat(start_iso)
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=timezone.utc)
            duration_sec = round(max(0.0, (completed_dt - start_dt).total_seconds()), 1)
        except Exception:
            duration_sec = None

    COMPLETED_JOBS.insert(0, {
        **result.model_dump(),
        "preset_label": prior.get("preset_label") or _preset_label_for_code(result.code),
        "started_at": start_iso,
        "duration_sec": duration_sec,
        "completed_at": completed_dt.isoformat(),
    })
    del COMPLETED_JOBS[MAX_COMPLETED_HISTORY:]
    return {"status": "received", "job_id": result.job_id}


@app.get("/api/v1/providers")
def list_providers():
    return {"providers": [enrich_provider(p) for p in PROVIDERS.values()]}


@app.get("/api/v1/state")
def get_state():
    return JSONResponse({
        "providers": [enrich_provider(p) for p in PROVIDERS.values()],
        "active_jobs": list(ACTIVE_JOBS.values()),
        "completed_jobs": COMPLETED_JOBS[:15],
    })


def json_code_literal(data) -> str:
    """Safely serialize Python data into an inline JS literal."""
    return json.dumps(data).replace("</", "<\\/")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    enriched = [enrich_provider(p) for p in PROVIDERS.values()]
    node_options_html = '<option value="__all__">All Nodes</option>'
    for p in enriched:
        mid = html.escape(p["machine_id"])
        gpu_short = html.escape(p.get("gpu_name") or "Worker")
        node_options_html += f'<option value="{mid}">{mid} — {gpu_short}</option>'

    presets_payload = {
        k: {"label": v["label"], "code": v["code"]} for k, v in PRESETS.items()
    }
    default_editor_code = html.escape(PRESETS["gpu_telemetry"]["code"])
    empty_hidden_cls = "hidden" if enriched else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GPU Fabric — Decentralized Compute Controller</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    body {{
      background-color: #F8FAFC;
      color: #0F172A;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    }}
    .tabular-nums {{
      font-variant-numeric: tabular-nums;
    }}
  </style>
</head>
<body class="min-h-screen bg-[#F8FAFC] text-slate-900 antialiased selection:bg-[#76B900]/20 selection:text-slate-900">
  <div class="max-w-6xl mx-auto px-4 sm:px-6 py-8 space-y-8">

    <!-- Header -->
    <header class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-6 border-b border-[#E2E8F0]">
      <div class="flex items-center gap-3.5">
        <div class="w-10 h-10 rounded-xl bg-white border border-[#E2E8F0] shadow-sm flex items-center justify-center shrink-0">
          <svg class="w-5 h-5 text-[#76B900]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="6" y="6" width="12" height="12" rx="2" />
            <path d="M9 9h6v6H9z" fill="rgba(118,185,0,0.18)" />
            <path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" />
          </svg>
        </div>
        <div>
          <div class="flex items-center gap-2.5">
            <h1 class="text-xl font-bold tracking-tight text-slate-900">GPU Fabric</h1>
            <span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-[#76B900]/10 text-[#4D7C0F] border border-[#76B900]/30">
              <span class="w-1.5 h-1.5 rounded-full bg-[#76B900]"></span>
              Prototype Mesh
            </span>
          </div>
          <p class="text-sm text-slate-500">Live multi-node hardware telemetry &amp; remote Python/CUDA dispatch</p>
        </div>
      </div>

      <div class="flex items-center gap-2 text-xs text-slate-500">
        <span id="poll-indicator" class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white border border-[#E2E8F0] font-medium text-slate-600 tabular-nums">
          <span class="w-2 h-2 rounded-full bg-[#76B900]"></span>
          Live · /api/v1/state
        </span>
      </div>
    </header>

    <!-- 2. Dynamic Cluster Overview Strip -->
    <section aria-label="Cluster Overview" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="bg-white border border-[#E2E8F0] rounded-xl p-5 shadow-xs space-y-1.5">
        <div class="text-xs font-medium uppercase tracking-wider text-slate-500">Active Nodes</div>
        <div id="stat-nodes" class="text-2xl font-bold text-slate-900 tabular-nums">0 / 0</div>
        <div id="stat-nodes-sub" class="text-xs text-slate-500 tabular-nums">Waiting for worker heartbeats</div>
      </div>

      <div class="bg-white border border-[#E2E8F0] rounded-xl p-5 shadow-xs space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-medium uppercase tracking-wider text-slate-500">Avg GPU Load</span>
          <span id="stat-gpu-count" class="text-xs text-slate-400 tabular-nums">0 GPUs</span>
        </div>
        <div id="stat-gpu-load" class="text-2xl font-bold text-slate-900 tabular-nums">N/A</div>
        <div class="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
          <div id="stat-gpu-bar" class="h-full bg-[#76B900] transition-all duration-500" style="width: 0%"></div>
        </div>
      </div>

      <div class="bg-white border border-[#E2E8F0] rounded-xl p-5 shadow-xs space-y-1.5">
        <div class="text-xs font-medium uppercase tracking-wider text-slate-500">Cluster VRAM</div>
        <div id="stat-vram" class="text-2xl font-bold text-slate-900 tabular-nums">N/A</div>
        <div id="stat-vram-sub" class="text-xs text-slate-500 tabular-nums">Used / Total across GPUs</div>
      </div>

      <div class="bg-white border border-[#E2E8F0] rounded-xl p-5 shadow-xs space-y-1.5">
        <div class="text-xs font-medium uppercase tracking-wider text-slate-500">Cluster CPU &amp; RAM</div>
        <div id="stat-cpu-ram" class="text-2xl font-bold text-slate-900 tabular-nums">N/A</div>
        <div id="stat-cpu-ram-sub" class="text-xs text-slate-500 tabular-nums">RAM Used / Total</div>
      </div>
    </section>

    <!-- 3. Connected Worker Nodes Section -->
    <section class="space-y-4">
      <div class="flex items-center justify-between">
        <div>
          <h2 class="text-base font-semibold text-slate-900">Connected Worker Nodes</h2>
          <p class="text-xs text-slate-500">Click any node card to target it in the Compute Runner below</p>
        </div>
        <span id="nodes-badge" class="text-xs font-medium text-slate-500 tabular-nums">0 registered</span>
      </div>

      <div id="empty-providers-card" class="{empty_hidden_cls} bg-white border border-[#E2E8F0] rounded-xl p-8 text-center space-y-2">
        <div class="text-sm font-semibold text-slate-700">No worker nodes connected yet</div>
        <p class="text-xs text-slate-500">
          Run <code class="px-1.5 py-0.5 rounded bg-slate-100 border border-[#E2E8F0] text-slate-800 font-mono">python agent.py</code> on a machine to start reporting telemetry.
        </p>
      </div>

      <div id="providers-grid" class="grid grid-cols-1 md:grid-cols-2 gap-5"></div>
    </section>

    <!-- 4. Compute Runner & Code Workspace -->
    <section class="bg-white border border-[#E2E8F0] rounded-xl p-6 shadow-xs space-y-6">
      <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold text-slate-900">Compute Runner &amp; Code Workspace</h2>
          <p class="text-xs text-slate-500">Select a target machine and preset, or edit custom Python/CUDA code before dispatching</p>
        </div>
        <div class="flex items-center gap-2">
          <label for="target-machine-select" class="text-xs font-medium text-slate-600 whitespace-nowrap">Target Node</label>
          <select
            id="target-machine-select"
            class="w-full sm:w-auto sm:max-w-xs bg-white border border-[#E2E8F0] rounded-lg px-3 py-2 text-sm font-mono text-slate-800 outline-none focus:border-[#76B900] focus:ring-2 focus:ring-[#76B900]/20 transition"
          >
            {node_options_html}
          </select>
        </div>
      </div>

      <!-- Preset Buttons -->
      <div class="flex flex-wrap items-center gap-2" role="group" aria-label="Compute Presets">
        <button type="button" data-preset-key="gpu_telemetry" class="preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#76B900] bg-[#76B900]/10 text-[#3F6212] transition cursor-pointer">
          GPU Snapshot
        </button>
        <button type="button" data-preset-key="max_gpu" class="preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#E2E8F0] bg-white hover:border-[#76B900] text-slate-700 transition cursor-pointer">
          FP32 Matrix Stress
        </button>
        <button type="button" data-preset-key="vram_burn" class="preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#E2E8F0] bg-white hover:border-[#76B900] text-slate-700 transition cursor-pointer">
          VRAM Burn
        </button>
        <button type="button" data-preset-key="max_cpu" class="preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#E2E8F0] bg-white hover:border-[#76B900] text-slate-700 transition cursor-pointer">
          CPU Stress
        </button>
        <button type="button" data-preset-key="custom" class="preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#E2E8F0] bg-white hover:border-[#76B900] text-slate-700 transition cursor-pointer">
          Custom Script
        </button>
      </div>

      <!-- Form & Spacious Code Editor -->
      <form action="/api/v1/jobs" method="post" id="dispatch-form" class="space-y-4">
        <input type="hidden" name="machine_id" id="form-machine-id" value="__all__" />
        <input type="hidden" name="preset" id="form-preset" value="gpu_telemetry" />

        <div class="space-y-1.5">
          <div class="flex items-center justify-between text-xs text-slate-500">
            <span class="font-medium">Python / PyTorch / CUDA Payload</span>
            <span id="editor-line-count" class="font-mono tabular-nums">1 line</span>
          </div>
          <textarea
            id="code-editor"
            name="code"
            spellcheck="false"
            placeholder="# Write custom Python, PyTorch, or CUDA code to run on the target worker..."
            class="w-full min-h-[280px] p-4 rounded-lg bg-slate-50 border border-[#E2E8F0] font-mono text-sm leading-6 text-slate-800 outline-none focus:bg-white focus:border-[#76B900] focus:ring-2 focus:ring-[#76B900]/20 transition resize-y"
          >{default_editor_code}</textarea>
        </div>

        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <p id="target-summary" class="text-xs text-slate-500">
            Dispatching to: <span class="font-mono font-semibold text-slate-800">All Nodes</span>
          </p>
          <button
            type="submit"
            class="bg-[#76B900] hover:bg-[#659F00] text-white font-semibold px-6 py-2.5 rounded-lg shadow-xs transition cursor-pointer"
          >
            Dispatch Job
          </button>
        </div>
      </form>
    </section>

    <!-- 5. Live Executions & Worker Output Section -->
    <section class="space-y-4">
      <div class="flex items-center justify-between">
        <div>
          <h2 class="text-base font-semibold text-slate-900">Live Executions &amp; Worker Output</h2>
          <p class="text-xs text-slate-500">Execution timeline, extracted telemetry highlights, and full worker output</p>
        </div>
        <span id="jobs-count-label" class="text-xs font-medium text-slate-500 tabular-nums">0 jobs</span>
      </div>

      <div id="executions-list" class="space-y-4">
        <div class="bg-white border border-[#E2E8F0] rounded-xl p-8 text-center text-sm text-slate-500">
          No jobs dispatched yet. Choose a node and preset above to run your first job.
        </div>
      </div>
    </section>

  </div>

  <script>
    const PRESETS = {json_code_literal(presets_payload)};
    const INITIAL_STATE = {json_code_literal({
        "providers": enriched,
        "active_jobs": list(ACTIVE_JOBS.values()),
        "completed_jobs": COMPLETED_JOBS[:15],
    })};
    const CUSTOM_STARTER = "import platform, psutil\\n\\nprint(f'Host: {{platform.node()}} | CPU: {{psutil.cpu_percent(interval=0.5)}}%')\\n";

    function esc(s) {{
      return String(s ?? "").replace(/[&<>"']/g, c => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }}[c]));
    }}

    function fmtVramPair(usedMb, totalMb) {{
      if (totalMb == null) return "N/A";
      const total = Number(totalMb);
      const used = usedMb != null ? Number(usedMb) : 0;
      if (total >= 1024) {{
        return `${{(used / 1024).toFixed(1)}} / ${{(total / 1024).toFixed(1)}} GB`;
      }}
      return `${{used.toFixed(0)}} / ${{total.toFixed(0)}} MB`;
    }}

    function fmtRamPair(usedGb, totalGb) {{
      if (totalGb == null) return "N/A";
      const total = Number(totalGb);
      if (usedGb != null) {{
        return `${{Number(usedGb).toFixed(1)}} / ${{total.toFixed(1)}} GB`;
      }}
      return `${{total.toFixed(1)}} GB total`;
    }}

    function getHeartbeatInfo(lastSeenIso, isBusy) {{
      const parsed = Date.parse(lastSeenIso);
      if (Number.isNaN(parsed)) {{
        return {{
          age: 9999,
          state: "stale",
          text: "● Stale · unknown",
          cls: "bg-red-50 text-red-700 border border-red-200",
        }};
      }}
      const age = Math.max(0, Math.floor((Date.now() - parsed) / 1000));
      if (age <= 10) {{
        return {{
          age,
          state: "live",
          text: isBusy ? `● Busy · ${{age}}s ago` : `● Live · ${{age}}s ago`,
          cls: "bg-[#76B900]/10 text-[#3F6212] border border-[#76B900]/30",
        }};
      }}
      if (age <= 45) {{
        return {{
          age,
          state: "idle",
          text: `● Idle · ${{age}}s ago`,
          cls: "bg-amber-50 text-amber-700 border border-amber-200",
        }};
      }}
      return {{
        age,
        state: "stale",
        text: `● Stale · ${{age}}s ago`,
        cls: "bg-red-50 text-red-700 border border-red-200",
      }};
    }}

    function renderClusterOverview(providers) {{
      const total = providers.length;
      let liveCount = 0;
      let idleCount = 0;
      let staleCount = 0;

      const gpuUtils = [];
      let vramUsedSumMb = 0;
      let vramTotalSumMb = 0;
      let vramNodeCount = 0;

      const cpuUtils = [];
      let ramUsedSumGb = 0;
      let ramTotalSumGb = 0;
      let ramUsedCount = 0;

      providers.forEach(p => {{
        const hb = getHeartbeatInfo(p.last_seen, p.busy);
        if (hb.state === "live") liveCount += 1;
        else if (hb.state === "idle") idleCount += 1;
        else staleCount += 1;

        if (p.gpu_util_pct != null) gpuUtils.push(Number(p.gpu_util_pct));
        if (p.vram_total_mb != null) {{
          vramNodeCount += 1;
          vramTotalSumMb += Number(p.vram_total_mb);
          const used = p.vram_used_mb != null
            ? Number(p.vram_used_mb)
            : (p.vram_free_mb != null ? Math.max(0, Number(p.vram_total_mb) - Number(p.vram_free_mb)) : 0);
          vramUsedSumMb += used;
        }}

        if (p.cpu_util_pct != null) cpuUtils.push(Number(p.cpu_util_pct));
        if (p.ram_total_gb != null) ramTotalSumGb += Number(p.ram_total_gb);
        if (p.ram_used_gb != null) {{
          ramUsedCount += 1;
          ramUsedSumGb += Number(p.ram_used_gb);
        }}
      }});

      const onlineOrIdle = liveCount + idleCount;
      document.getElementById("stat-nodes").textContent = `${{onlineOrIdle}} / ${{total}}`;
      document.getElementById("stat-nodes-sub").textContent = total === 0
        ? "Waiting for worker heartbeats"
        : `${{liveCount}} live · ${{idleCount}} idle · ${{staleCount}} stale`;

      if (gpuUtils.length > 0) {{
        const avgGpu = gpuUtils.reduce((a, b) => a + b, 0) / gpuUtils.length;
        document.getElementById("stat-gpu-load").textContent = `${{avgGpu.toFixed(1)}}%`;
        document.getElementById("stat-gpu-bar").style.width = `${{Math.min(100, Math.max(0, avgGpu))}}%`;
        document.getElementById("stat-gpu-count").textContent = `${{gpuUtils.length}} GPU${{gpuUtils.length === 1 ? "" : "s"}}`;
      }} else {{
        document.getElementById("stat-gpu-load").textContent = "N/A";
        document.getElementById("stat-gpu-bar").style.width = "0%";
        document.getElementById("stat-gpu-count").textContent = "0 reporting";
      }}

      if (vramNodeCount > 0) {{
        document.getElementById("stat-vram").textContent = fmtVramPair(vramUsedSumMb, vramTotalSumMb);
        const vramPct = vramTotalSumMb > 0 ? (vramUsedSumMb / vramTotalSumMb * 100).toFixed(1) : "0.0";
        document.getElementById("stat-vram-sub").textContent = `${{vramPct}}% allocated across ${{vramNodeCount}} GPU node${{vramNodeCount === 1 ? "" : "s"}}`;
      }} else {{
        document.getElementById("stat-vram").textContent = "N/A";
        document.getElementById("stat-vram-sub").textContent = "No VRAM telemetry reported";
      }}

      if (total > 0) {{
        const avgCpuText = cpuUtils.length > 0
          ? `${{(cpuUtils.reduce((a, b) => a + b, 0) / cpuUtils.length).toFixed(1)}}% CPU`
          : "CPU N/A";
        document.getElementById("stat-cpu-ram").textContent = avgCpuText;
        document.getElementById("stat-cpu-ram-sub").textContent = ramUsedCount === total
          ? `RAM: ${{ramUsedSumGb.toFixed(1)}} / ${{ramTotalSumGb.toFixed(1)}} GB`
          : `RAM Total: ${{ramTotalSumGb.toFixed(1)}} GB`;
      }} else {{
        document.getElementById("stat-cpu-ram").textContent = "N/A";
        document.getElementById("stat-cpu-ram-sub").textContent = "RAM Used / Total";
      }}
    }}

    function formatTempDisplay(p) {{
      const hasGpuT = p.gpu_temp_c != null;
      const hasCpuT = p.cpu_temp_c != null;
      if (hasGpuT && hasCpuT) return `GPU ${{Number(p.gpu_temp_c).toFixed(0)}}°C · CPU ${{Number(p.cpu_temp_c).toFixed(0)}}°C`;
      if (hasGpuT) return `${{Number(p.gpu_temp_c).toFixed(0)}}°C`;
      if (hasCpuT) return `${{Number(p.cpu_temp_c).toFixed(0)}}°C`;
      return "--°C";
    }}

    function getNodeMetrics(p) {{
      const hb = getHeartbeatInfo(p.last_seen, p.busy);
      const hasGpuLoad = p.gpu_util_pct != null;
      const gpuLoadNum = hasGpuLoad ? Number(p.gpu_util_pct) : 0;
      const gpuLoadText = hasGpuLoad ? `${{gpuLoadNum.toFixed(1)}}%` : "N/A";

      const vramUsed = p.vram_used_mb != null
        ? p.vram_used_mb
        : (p.vram_total_mb != null && p.vram_free_mb != null ? Math.max(0, Number(p.vram_total_mb) - Number(p.vram_free_mb)) : null);
      const vramText = fmtVramPair(vramUsed, p.vram_total_mb);

      const cpuText = p.cpu_util_pct != null ? `${{Number(p.cpu_util_pct).toFixed(1)}}%` : "N/A";
      const tempText = formatTempDisplay(p);
      const ramText = fmtRamPair(p.ram_used_gb, p.ram_total_gb);
      const powerText = p.gpu_power_w != null ? `${{Number(p.gpu_power_w).toFixed(1)}} W` : "--W";
      return {{ hb, hasGpuLoad, gpuLoadNum, gpuLoadText, vramText, cpuText, tempText, ramText, powerText }};
    }}

    function createNodeCard(p) {{
      const m = getNodeMetrics(p);
      const selectedId = document.getElementById("target-machine-select").value;
      const isSelected = selectedId === p.machine_id;
      const cardHighlight = isSelected
        ? "border-[#76B900] ring-2 ring-[#76B900]/20"
        : "border-[#E2E8F0] hover:border-[#76B900]/60";

      const card = document.createElement("div");
      card.setAttribute("data-machine-id", p.machine_id);
      card.setAttribute("data-last-seen", p.last_seen || "");
      card.setAttribute("data-busy", p.busy ? "1" : "0");
      card.className = `node-card flex flex-col justify-between h-full cursor-pointer bg-white border ${{cardHighlight}} rounded-xl p-6 shadow-xs transition space-y-4`;
      card.innerHTML = `
          <div class="flex items-start justify-between gap-3">
            <div class="min-w-0 space-y-1">
              <div class="flex items-center gap-2 flex-wrap">
                <h3 class="node-id font-mono font-bold text-sm text-slate-900 truncate">${{esc(p.machine_id)}}</h3>
                <span class="node-os px-2 py-0.5 rounded-md text-[11px] font-medium bg-slate-100 text-slate-600 border border-[#E2E8F0]">${{esc(p.os)}}</span>
              </div>
              <p class="node-gpu text-xs text-slate-600 truncate">${{esc(p.gpu_name)}}</p>
              <p class="node-cpu text-xs text-slate-400 truncate">${{esc(p.cpu)}}</p>
            </div>
            <span class="hb-pill shrink-0 inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium tabular-nums ${{m.hb.cls}}">
              ${{esc(m.hb.text)}}
            </span>
          </div>

          <div class="grid grid-cols-2 gap-4 pt-4 border-t border-slate-100">
            <div class="space-y-1.5">
              <div class="flex items-center justify-between text-xs">
                <span class="text-slate-500 font-medium">GPU Load</span>
                <span class="node-gpu-load font-semibold text-slate-900 tabular-nums">${{esc(m.gpuLoadText)}}</span>
              </div>
              <div class="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                <div class="node-gpu-bar h-full bg-[#76B900] transition-all duration-500" style="width: ${{m.hasGpuLoad ? Math.min(100, Math.max(0, m.gpuLoadNum)) : 0}}%"></div>
              </div>
            </div>

            <div class="space-y-1">
              <div class="text-xs text-slate-500 font-medium">VRAM</div>
              <div class="node-vram text-sm font-semibold text-slate-900 tabular-nums">${{esc(m.vramText)}}</div>
            </div>

            <div class="space-y-1">
              <div class="text-xs text-slate-500 font-medium">CPU Load &amp; Temp</div>
              <div class="node-cpu-temp text-sm font-semibold text-slate-900 tabular-nums leading-snug">${{esc(m.cpuText)}} · ${{esc(m.tempText)}}</div>
            </div>

            <div class="space-y-1">
              <div class="text-xs text-slate-500 font-medium">System RAM &amp; Power</div>
              <div class="node-ram-power text-sm font-semibold text-slate-900 tabular-nums leading-snug">${{esc(m.ramText)}} · ${{esc(m.powerText)}}</div>
            </div>
          </div>
      `;
      return card;
    }}

    function updateNodeCardInPlace(card, p) {{
      const m = getNodeMetrics(p);
      card.setAttribute("data-last-seen", p.last_seen || "");
      card.setAttribute("data-busy", p.busy ? "1" : "0");
      card.querySelector(".node-os").textContent = p.os || "";
      card.querySelector(".node-gpu").textContent = p.gpu_name || "";
      card.querySelector(".node-cpu").textContent = p.cpu || "";
      const pill = card.querySelector(".hb-pill");
      pill.className = `hb-pill shrink-0 inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium tabular-nums ${{m.hb.cls}}`;
      pill.textContent = m.hb.text;
      card.querySelector(".node-gpu-load").textContent = m.gpuLoadText;
      card.querySelector(".node-gpu-bar").style.width = `${{m.hasGpuLoad ? Math.min(100, Math.max(0, m.gpuLoadNum)) : 0}}%`;
      card.querySelector(".node-vram").textContent = m.vramText;
      card.querySelector(".node-cpu-temp").textContent = `${{m.cpuText}} · ${{m.tempText}}`;
      card.querySelector(".node-ram-power").textContent = `${{m.ramText}} · ${{m.powerText}}`;
    }}

    function renderProviders(providers) {{
      const list = providers || [];
      document.getElementById("nodes-badge").textContent = `${{list.length}} registered`;
      const emptyCard = document.getElementById("empty-providers-card");
      const grid = document.getElementById("providers-grid");
      const hasProviders = list.length > 0;

      if (emptyCard) {{
        emptyCard.classList.toggle("hidden", hasProviders);
        emptyCard.style.display = hasProviders ? "none" : "";
      }}

      if (!hasProviders) {{
        grid.innerHTML = "";
        return;
      }}

      const existingMap = new Map();
      Array.from(grid.querySelectorAll(".node-card")).forEach(card => {{
        existingMap.set(card.getAttribute("data-machine-id"), card);
      }});
      const incomingIds = new Set(list.map(p => p.machine_id));
      existingMap.forEach((card, id) => {{
        if (!incomingIds.has(id)) card.remove();
      }});

      list.forEach(p => {{
        const existing = existingMap.get(p.machine_id);
        if (existing) {{
          updateNodeCardInPlace(existing, p);
        }} else {{
          grid.appendChild(createNodeCard(p));
        }}
      }});
    }}

    function syncTargetMachineUI(machineId) {{
      document.getElementById("form-machine-id").value = machineId;
      const summary = document.getElementById("target-summary");
      const label = machineId === "__all__" ? "All Nodes" : machineId;
      summary.innerHTML = `Dispatching to: <span class="font-mono font-semibold text-slate-800">${{esc(label)}}</span>`;

      document.querySelectorAll(".node-card").forEach(card => {{
        const isMatch = card.getAttribute("data-machine-id") === machineId;
        card.classList.toggle("border-[#76B900]", isMatch);
        card.classList.toggle("ring-2", isMatch);
        card.classList.toggle("ring-[#76B900]/20", isMatch);
        card.classList.toggle("border-[#E2E8F0]", !isMatch);
      }});
    }}

    function selectTargetNode(machineId) {{
      const sel = document.getElementById("target-machine-select");
      if (Array.from(sel.options).some(o => o.value === machineId)) {{
        sel.value = machineId;
        syncTargetMachineUI(machineId);
      }}
    }}

    let lastSelectSig = "";
    function syncTargetDropdown(providers) {{
      const sel = document.getElementById("target-machine-select");
      const sig = JSON.stringify(providers.map(p => [p.machine_id, p.gpu_name || ""]));
      if (sig === lastSelectSig) {{
        syncTargetMachineUI(sel.value || "__all__");
        return;
      }}
      lastSelectSig = sig;
      const prev = sel.value || "__all__";
      const opts = ['<option value="__all__">All Nodes</option>'];
      providers.forEach(p => {{
        opts.push(`<option value="${{esc(p.machine_id)}}">${{esc(p.machine_id)}} — ${{esc(p.gpu_name || "Worker")}}</option>`);
      }});
      sel.innerHTML = opts.join("");
      sel.value = Array.from(sel.options).some(o => o.value === prev) ? prev : "__all__";
      syncTargetMachineUI(sel.value);
    }}

    function jobStatusBadge(status) {{
      const s = String(status || "Completed");
      const upper = s.toUpperCase();
      if (upper === "COMPLETED") {{
        return `<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-[#76B900]/10 text-[#3F6212] border border-[#76B900]/30">Completed</span>`;
      }}
      if (upper === "RUNNING" || upper === "DISPATCHED" || upper === "QUEUED") {{
        return `<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-sky-50 text-sky-700 border border-sky-200">${{esc(s)}}</span>`;
      }}
      if (upper === "TIMED OUT") {{
        return `<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-50 text-amber-700 border border-amber-200">Timed Out</span>`;
      }}
      return `<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-red-50 text-red-700 border border-red-200">${{esc(s)}}</span>`;
    }}

    function fmtTime(isoStr) {{
      if (!isoStr) return "In progress";
      const d = new Date(isoStr);
      if (Number.isNaN(d.getTime())) return isoStr;
      return d.toLocaleTimeString([], {{ hour12: false }});
    }}

    const openCodeJobIds = new Set();

    function extractTelemetryChips(outputText) {{
      const text = String(outputText || "");
      if (!text) return [];
      const chips = [];

      const cpuMatch = text.match(/(?:CPU Load|Post-Load CPU)\\s*:\\s*([0-9]+(?:\\.[0-9]+)?%)/i);
      if (cpuMatch) chips.push({{ label: "CPU", value: cpuMatch[1], accent: false }});

      const ramMatch = text.match(/RAM\\s*:\\s*([0-9.]+\\s*\\/\\s*[0-9.]+\\s*GB(?:\\s*\\([^)]+\\))?)/i);
      if (ramMatch) chips.push({{ label: "RAM", value: ramMatch[1], accent: false }});

      const gpuUtilMatch = text.match(/(?:GPU Utilization\\s*:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*%|Util:\\s*([0-9]+(?:\\.[0-9]+)?%))/i);
      if (gpuUtilMatch) {{
        const val = gpuUtilMatch[1] ? `${{gpuUtilMatch[1]}}%` : gpuUtilMatch[2];
        chips.push({{ label: "GPU", value: val, accent: true }});
      }}

      const vramMatch = text.match(/(?:VRAM Used\\/Total\\s*:\\s*([0-9.]+\\s*\\/\\s*[0-9.]+\\s*MiB(?:\\s*\\([^)]+\\))?)|VRAM\\s*:\\s*([0-9.]+\\/[0-9.]+\\s*MiB(?:\\s*\\([^)]+\\))?))/i);
      if (vramMatch) chips.push({{ label: "VRAM", value: vramMatch[1] || vramMatch[2], accent: true }});

      const tempMatch = text.match(/(?:Temperature\\s*:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*C|Temp:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*C)/i);
      if (tempMatch) chips.push({{ label: "Temp", value: `${{tempMatch[1] || tempMatch[2]}}°C`, accent: false }});

      const powerMatch = text.match(/(?:Power Draw\\s*:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*W|Power:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*W)/i);
      if (powerMatch) chips.push({{ label: "Power", value: `${{powerMatch[1] || powerMatch[2]}} W`, accent: false }});

      const computeMatch = text.match(/Compute Avg:\\s*([0-9.]+\\s*GFLOPS)|([0-9.]+\\s*Mops\\/s)/i);
      if (computeMatch) chips.push({{ label: "Throughput", value: computeMatch[1] || computeMatch[2], accent: true }});

      return chips;
    }}

    function formatDuration(j, isActive) {{
      if (!isActive && j.duration_sec != null) {{
        return `${{Number(j.duration_sec).toFixed(1)}}s`;
      }}
      const startIso = j.started_at || j.dispatched_at || j.created_at;
      if (isActive && startIso) {{
        const startMs = Date.parse(startIso);
        if (!Number.isNaN(startMs)) {{
          const secs = Math.max(0, (Date.now() - startMs) / 1000);
          return `${{secs.toFixed(1)}}s`;
        }}
      }}
      return "--";
    }}

    function renderTelemetryChipsHtml(chips) {{
      if (!chips || chips.length === 0) return "";
      return `
        <div class="flex flex-wrap items-center gap-2">
          ${{chips.map(c => c.accent
            ? `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[#76B900]/10 text-[#3F6212] border border-[#76B900]/30 tabular-nums"><span class="text-[#4D7C0F] font-semibold">${{esc(c.label)}}:</span> ${{esc(c.value)}}</span>`
            : `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-slate-100 text-slate-700 border border-[#E2E8F0] tabular-nums"><span class="text-slate-500 font-semibold">${{esc(c.label)}}:</span> ${{esc(c.value)}}</span>`
          ).join("")}}
        </div>
      `;
    }}

    function buildExecutionCardHtml(j, isActive) {{
      const jobId = j.job_id;
      const status = j.status || (isActive ? "Running" : "Completed");
      const duration = formatDuration(j, isActive);
      const timestamp = isActive ? "In progress" : fmtTime(j.completed_at);
      const outputText = isActive ? (j.progress_note || "Executing...") : (j.output || "(no output)");
      const chips = isActive ? [] : extractTelemetryChips(outputText);
      const codeLines = (j.code || "").replace(/\\n$/, "").split("\\n").length;
      const isOpen = openCodeJobIds.has(String(jobId)) ? "open" : "";
      const leftAccent = isActive
        ? "border-l-4 border-l-sky-500"
        : (String(status).toUpperCase() === "COMPLETED"
            ? "border-l-4 border-l-[#76B900]"
            : (String(status).toUpperCase() === "TIMED OUT" ? "border-l-4 border-l-amber-500" : "border-l-4 border-l-red-500"));

      return `
        <article class="bg-white border border-[#E2E8F0] ${{leftAccent}} rounded-xl p-5 shadow-xs space-y-3.5">
          <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5">
            <div class="flex flex-wrap items-center gap-2.5">
              <span class="font-mono font-bold text-sm text-slate-900 tabular-nums">#${{esc(jobId)}}</span>
              <span class="px-2.5 py-0.5 rounded-md text-xs font-mono font-medium bg-slate-100 text-slate-700 border border-[#E2E8F0]">${{esc(j.machine_id)}}</span>
              <span class="text-sm font-semibold text-slate-800">${{esc(j.preset_label || "Compute Job")}}</span>
            </div>
            <div class="flex flex-wrap items-center gap-2.5 text-xs">
              ${{jobStatusBadge(status)}}
              <span class="inline-flex items-center px-2.5 py-0.5 rounded-md font-mono font-medium bg-slate-50 text-slate-600 border border-[#E2E8F0] tabular-nums" title="Execution duration">
                ${{esc(duration)}}
              </span>
              <span class="font-mono text-slate-500 tabular-nums">${{esc(timestamp)}}</span>
            </div>
          </div>

          ${{renderTelemetryChipsHtml(chips)}}

          <pre class="bg-slate-50 border border-[#E2E8F0] rounded-lg p-4 font-mono text-xs sm:text-[13px] leading-relaxed text-slate-800 whitespace-pre-wrap break-words">${{esc(outputText)}}</pre>

          <details data-job-code-id="${{esc(jobId)}}" ${{isOpen}} class="group">
            <summary class="cursor-pointer select-none inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-[#4D7C0F] transition">
              <span>View dispatched code (${{codeLines}} line${{codeLines === 1 ? "" : "s"}})</span>
            </summary>
            <pre class="mt-2.5 bg-slate-50 border border-[#E2E8F0] rounded-lg p-3.5 font-mono text-xs leading-5 text-slate-700 whitespace-pre-wrap break-words">${{esc(j.code)}}</pre>
          </details>
        </article>
      `;
    }}

    function renderExecutions(activeJobs, completedJobs) {{
      const active = activeJobs || [];
      const completed = completedJobs || [];
      const total = active.length + completed.length;
      document.getElementById("jobs-count-label").textContent = `${{total}} job${{total === 1 ? "" : "s"}}`;

      const list = document.getElementById("executions-list");
      if (total === 0) {{
        list.innerHTML = `
          <div class="bg-white border border-[#E2E8F0] rounded-xl p-8 text-center text-sm text-slate-500">
            No jobs dispatched yet. Choose a node and preset above to run your first job.
          </div>
        `;
        return;
      }}

      const cards = [
        ...active.map(j => buildExecutionCardHtml(j, true)),
        ...completed.map(j => buildExecutionCardHtml(j, false)),
      ];
      list.innerHTML = cards.join("");

      list.querySelectorAll("details[data-job-code-id]").forEach(det => {{
        det.addEventListener("toggle", () => {{
          const id = det.getAttribute("data-job-code-id");
          if (det.open) openCodeJobIds.add(id);
          else openCodeJobIds.delete(id);
        }});
      }});
    }}

    function updateHeartbeatTickers() {{
      document.querySelectorAll(".node-card[data-last-seen]").forEach(card => {{
        const hb = getHeartbeatInfo(
          card.getAttribute("data-last-seen"),
          card.getAttribute("data-busy") === "1"
        );
        const pill = card.querySelector(".hb-pill");
        if (pill) {{
          pill.className = `hb-pill shrink-0 inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium tabular-nums ${{hb.cls}}`;
          pill.textContent = hb.text;
        }}
      }});
    }}

    function setActivePresetPill(presetKey) {{
      document.querySelectorAll(".preset-btn").forEach(btn => {{
        const active = btn.getAttribute("data-preset-key") === presetKey;
        btn.className = active
          ? "preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#76B900] bg-[#76B900]/10 text-[#3F6212] transition cursor-pointer"
          : "preset-btn px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#E2E8F0] bg-white hover:border-[#76B900] text-slate-700 transition cursor-pointer";
      }});
    }}

    function updateLineCount() {{
      const editor = document.getElementById("code-editor");
      const trimmedTail = editor.value.replace(/\\n$/, "");
      const count = trimmedTail ? trimmedTail.split("\\n").length : (editor.value ? 1 : 0);
      document.getElementById("editor-line-count").textContent = `${{count}} line${{count === 1 ? "" : "s"}}`;
    }}

    function setPollStatus(ok) {{
      const el = document.getElementById("poll-indicator");
      if (!el) return;
      el.innerHTML = ok
        ? '<span class="w-2 h-2 rounded-full bg-[#76B900]"></span>Live · /api/v1/state'
        : '<span class="w-2 h-2 rounded-full bg-amber-500"></span>Reconnecting...';
    }}

    async function refreshState() {{
      try {{
        const res = await fetch("/api/v1/state");
        if (!res.ok) {{
          setPollStatus(false);
          return;
        }}
        const data = await res.json();
        const providers = data.providers || [];
        renderClusterOverview(providers);
        renderProviders(providers);
        syncTargetDropdown(providers);
        renderExecutions(data.active_jobs || [], data.completed_jobs || []);
        setPollStatus(true);
      }} catch (_) {{
        setPollStatus(false);
      }}
    }}

    document.getElementById("providers-grid").addEventListener("click", (e) => {{
      const card = e.target.closest(".node-card");
      if (card) {{
        const id = card.getAttribute("data-machine-id");
        if (id) selectTargetNode(id);
      }}
    }});

    document.getElementById("target-machine-select").addEventListener("change", (e) => {{
      syncTargetMachineUI(e.target.value);
    }});

    document.querySelectorAll(".preset-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const key = btn.getAttribute("data-preset-key");
        const editor = document.getElementById("code-editor");
        const presetField = document.getElementById("form-preset");
        setActivePresetPill(key);

        if (key === "custom") {{
          presetField.value = "";
          if (!editor.value.trim() || Object.values(PRESETS).some(p => p.code.trim() === editor.value.trim())) {{
            editor.value = CUSTOM_STARTER;
          }}
          updateLineCount();
          editor.focus();
          return;
        }}

        if (PRESETS[key]) {{
          editor.value = PRESETS[key].code;
          presetField.value = key;
          updateLineCount();
        }}
      }});
    }});

    document.getElementById("code-editor").addEventListener("input", () => {{
      const editor = document.getElementById("code-editor");
      const current = editor.value.trim();
      let matchedKey = "";
      for (const [key, info] of Object.entries(PRESETS)) {{
        if (info.code.trim() === current) {{
          matchedKey = key;
          break;
        }}
      }}
      document.getElementById("form-preset").value = matchedKey;
      setActivePresetPill(matchedKey || "custom");
      updateLineCount();
    }});

    // Initial render
    renderClusterOverview(INITIAL_STATE.providers || []);
    renderProviders(INITIAL_STATE.providers || []);
    syncTargetDropdown(INITIAL_STATE.providers || []);
    renderExecutions(INITIAL_STATE.active_jobs || [], INITIAL_STATE.completed_jobs || []);
    updateLineCount();

    setInterval(updateHeartbeatTickers, 1000);
    setInterval(refreshState, 3000);
    refreshState();
  </script>
</body>
</html>
"""
