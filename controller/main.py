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
        "label": "VRAM Memory Burn",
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
        "label": "Max Multi-Core CPU + RAM Stress",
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
    "gpu_telemetry": {
        "label": "Live GPU & Hardware Snapshot",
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
}


class HeartbeatPayload(BaseModel):
    machine_id: str
    agent_url: str
    os: str
    cpu: str
    ram_total_gb: float
    gpu_name: str
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    vram_used_mb: float | None = None
    gpu_util_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    cpu_util_pct: float | None = None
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
        return (9999, "Offline / Stale (unknown)", "hb-stale")

    if age <= 10:
        return (age, f"Online ({age}s ago)", "hb-online")
    if age <= 45:
        return (age, f"Idle ({age}s ago)", "hb-idle")
    return (age, f"Offline / Stale ({age}s ago)", "hb-stale")


def enrich_provider(provider: dict) -> dict:
    """Return a copy of provider dict enriched with computed heartbeat age fields."""
    age_s, label, css_cls = compute_heartbeat_status(provider.get("last_seen", ""))
    return {
        **provider,
        "heartbeat_age_sec": age_s,
        "heartbeat_label": label,
        "heartbeat_class": css_cls,
    }


def _estimate_node_tflops(provider: dict) -> float:
    """Rough lightweight FP32 TFLOPS estimate for cluster summary display."""
    gpu = (provider.get("gpu_name") or "").upper()
    vram_mb = provider.get("vram_total_mb") or 0
    if not gpu or "NO NVIDIA" in gpu or "CPU ONLY" in gpu:
        return 0.5
    known = [
        ("4090", 82.6),
        ("4080", 48.7),
        ("4070 TI", 40.1),
        ("4070", 29.1),
        ("4060", 15.1),
        ("4050", 9.0),
        ("3090", 35.6),
        ("3080", 29.8),
        ("3070", 20.3),
        ("3060", 12.7),
        ("A100", 19.5),
        ("H100", 67.0),
        ("L4", 30.3),
        ("T4", 8.1),
    ]
    for token, tflops in known:
        if token in gpu:
            return tflops
    if vram_mb:
        return round(max(4.0, (float(vram_mb) / 1024.0) * 1.5), 1)
    return 8.0


def _preset_label_for_code(code: str) -> str:
    """Identify matching preset name for cleaner display in the executions table."""
    stripped = (code or "").strip()
    for key, info in PRESETS.items():
        if stripped == info["code"].strip():
            return info["label"]
    first_line = stripped.splitlines()[0] if stripped else "Custom Script"
    return f"Custom: {first_line[:44]}"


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
        nvidia_targets = [
            mid
            for mid, p in PROVIDERS.items()
            if p.get("vram_total_mb") is not None or "nvidia" in (p.get("gpu_name") or "").lower()
        ]
        targets = nvidia_targets if nvidia_targets else list(PROVIDERS.keys())
        for target_id in targets:
            _queue_job_for_machine(target_id, selected_code)
    else:
        _queue_job_for_machine(machine_id, selected_code)

    return RedirectResponse(url="/", status_code=303)


@app.post("/api/v1/job-status")
def job_status(payload: JobStatusPayload):
    if payload.job_id in ACTIVE_JOBS:
        ACTIVE_JOBS[payload.job_id]["status"] = payload.status
        ACTIVE_JOBS[payload.job_id]["progress_note"] = payload.progress_note
        ACTIVE_JOBS[payload.job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
    return {"status": "ok"}


@app.post("/api/v1/job-result")
def job_result(result: JobResultPayload):
    ACTIVE_JOBS.pop(result.job_id, None)
    COMPLETED_JOBS.insert(0, {
        **result.model_dump(),
        "preset_label": _preset_label_for_code(result.code),
        "completed_at": datetime.now(timezone.utc).isoformat(),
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


def json_code_literal(code: str) -> str:
    """Safely serialize Python code or dict into an inline JS literal."""
    return json.dumps(code).replace("</", "<\\/")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    enriched = [enrich_provider(p) for p in PROVIDERS.values()]
    active_count = sum(1 for p in enriched if p["heartbeat_age_sec"] <= 45)
    total_vram_gb = sum((p.get("vram_total_mb") or 0.0) / 1024.0 for p in enriched)
    total_tflops = sum(_estimate_node_tflops(p) for p in enriched)

    node_options_html = '<option value="__all__">All Available NVIDIA Nodes</option>'
    for p in enriched:
        mid = html.escape(p["machine_id"])
        gpu_short = html.escape(p.get("gpu_name") or "Worker")
        node_options_html += f'<option value="{mid}">{mid} — {gpu_short}</option>'

    presets_payload = {
        k: {"label": v["label"], "code": v["code"]} for k, v in PRESETS.items()
    }
    default_editor_code = html.escape(PRESETS["max_gpu"]["code"])

    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GPU FABRIC — Decentralized Compute Mesh</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    :root {{
      color-scheme: dark;
    }}
    body {{
      background-color: #0A0D10;
      color: #E2E8F0;
      background-image:
        radial-gradient(circle at 15% 0%, rgba(118, 185, 0, 0.08), transparent 38%),
        radial-gradient(circle at 85% 10%, rgba(0, 255, 102, 0.05), transparent 32%),
        linear-gradient(rgba(30, 41, 59, 0.22) 1px, transparent 1px),
        linear-gradient(90deg, rgba(30, 41, 59, 0.22) 1px, transparent 1px);
      background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
    }}
    ::-webkit-scrollbar {{
      width: 7px;
      height: 7px;
    }}
    ::-webkit-scrollbar-track {{
      background: #07090C;
    }}
    ::-webkit-scrollbar-thumb {{
      background: #1E293B;
      border-radius: 9999px;
    }}
    ::-webkit-scrollbar-thumb:hover {{
      background: #76B900;
    }}
    .mesh-glow {{
      box-shadow: 0 0 24px rgba(118, 185, 0, 0.14);
    }}
    @keyframes sparkPulse {{
      0%, 100% {{ opacity: 0.55; }}
      50% {{ opacity: 1; }}
    }}
    .spark-anim {{
      animation: sparkPulse 2.6s ease-in-out infinite;
    }}
  </style>
</head>
<body class="min-h-screen bg-[#0A0D10] text-slate-200 antialiased selection:bg-[#76B900]/30 selection:text-[#00FF66]">
  <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">

    <!-- Top Navigation / Header Bar -->
    <header class="bg-[#131921]/80 backdrop-blur-md border border-[#1E293B] rounded-2xl px-5 py-4 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 mesh-glow">
      <div class="flex items-center gap-4">
        <div class="w-11 h-11 rounded-xl bg-[#07090C] border border-[#76B900]/40 flex items-center justify-center shadow-[0_0_18px_rgba(118,185,0,0.28)] shrink-0">
          <svg class="w-6 h-6 text-[#76B900]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <rect x="6" y="6" width="12" height="12" rx="2" class="text-[#00FF66]" />
            <path d="M9 9h6v6H9z" fill="rgba(118,185,0,0.22)" />
            <path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" />
          </svg>
        </div>
        <div>
          <div class="flex flex-wrap items-center gap-3">
            <h1 class="text-xl sm:text-2xl font-extrabold tracking-wider text-white">GPU FABRIC</h1>
            <span class="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold rounded-full bg-[#76B900]/10 text-[#76B900] border border-[#76B900]/30 animate-pulse">● FABRIC MESH ACTIVE</span>
          </div>
          <p class="text-[11px] font-semibold tracking-[0.22em] text-slate-400 uppercase mt-0.5">DECENTRALIZED COMPUTE MESH</p>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2.5 text-xs font-mono">
        <div id="badge-active-nodes" class="px-3 py-1.5 rounded-lg bg-[#07090C] border border-[#76B900]/30 text-[#00FF66] font-semibold">
          {active_count} ACTIVE NODE{"" if active_count == 1 else "S"}
        </div>
        <div id="badge-total-compute" class="px-3 py-1.5 rounded-lg bg-[#07090C] border border-[#1E293B] text-slate-300">
          TOTAL COMPUTE: <span class="text-[#76B900] font-semibold">~{total_tflops:.1f} TFLOPS</span>
        </div>
        <div id="badge-total-vram" class="px-3 py-1.5 rounded-lg bg-[#07090C] border border-[#1E293B] text-slate-300">
          TOTAL VRAM: <span class="text-white font-semibold">{total_vram_gb:.1f} GB</span>
        </div>
        <div id="badge-latency" class="px-3 py-1.5 rounded-lg bg-[#07090C] border border-[#1E293B] text-slate-300">
          LATENCY: <span class="text-[#00FF66] font-semibold">~--ms</span>
        </div>
      </div>
    </header>

    <!-- Two-Column Main Grid -->
    <main class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">

      <!-- Left Column: Connected NVIDIA Worker Nodes -->
      <section class="lg:col-span-5 space-y-4">
        <div class="flex items-center justify-between px-1">
          <h2 class="text-xs font-bold tracking-[0.18em] text-slate-300 uppercase">CONNECTED NVIDIA WORKER NODES</h2>
          <span id="nodes-count-sub" class="text-[11px] font-mono text-slate-500">{len(enriched)} registered</span>
        </div>

        <div id="providers-list" class="space-y-4">
          <div id="no-providers-card" class="bg-[#131921]/80 backdrop-blur-md border border-[#1E293B] rounded-xl p-6 text-center space-y-2">
            <div class="text-sm font-semibold text-slate-300">No providers connected yet</div>
            <p class="text-xs text-slate-400">Waiting for worker agent heartbeat. Run <code class="px-1.5 py-0.5 rounded bg-[#07090C] text-[#76B900] border border-[#1E293B]">python agent.py</code> on a GPU node to join the mesh.</p>
          </div>
        </div>
      </section>

      <!-- Right Column: Dispatch Compute Job -->
      <section class="lg:col-span-7 space-y-4">
        <div class="flex items-center justify-between px-1">
          <h2 class="text-xs font-bold tracking-[0.18em] text-slate-300 uppercase">DISPATCH COMPUTE JOB</h2>
          <span class="text-[11px] font-mono text-[#76B900]">TARGETED MESH EXECUTION</span>
        </div>

        <div class="bg-[#131921]/80 backdrop-blur-md border border-[#1E293B] rounded-2xl p-5 sm:p-6 space-y-5">

          <!-- Target Node Selector -->
          <div>
            <label for="target-machine-select" class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              Target Node
            </label>
            <select
              id="target-machine-select"
              class="w-full bg-[#07090C] text-slate-100 text-sm font-mono border border-[#1E293B] rounded-lg px-3.5 py-2.5 outline-none focus:border-[#76B900] focus:ring-1 focus:ring-[#76B900]/30 transition"
            >
              {node_options_html}
            </select>
          </div>

          <!-- Quick Stress Presets -->
          <div>
            <div class="flex items-center justify-between mb-2">
              <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">Quick Stress Presets</span>
              <span class="text-[11px] text-slate-500 font-mono">Routes to selected Target Node</span>
            </div>
            <div class="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <form action="/api/v1/jobs" method="post" class="preset-dispatch-form">
                <input type="hidden" name="machine_id" value="__all__" class="synced-machine-id" />
                <input type="hidden" name="preset" value="max_gpu" />
                <button
                  type="submit"
                  class="w-full h-full text-left bg-[#07090C]/90 hover:bg-[#0D131A] border border-[#1E293B] hover:border-[#76B900]/70 hover:shadow-[0_0_18px_rgba(118,185,0,0.16)] rounded-xl p-3.5 transition-all duration-200 group"
                >
                  <div class="flex items-center justify-between">
                    <span class="text-sm font-bold text-white group-hover:text-[#00FF66] transition">⚡ FP32 Matrix Stress</span>
                  </div>
                  <p class="text-[11px] text-slate-400 mt-1 leading-relaxed">Bold matrix benchmark, heavy GPU load</p>
                </button>
              </form>

              <form action="/api/v1/jobs" method="post" class="preset-dispatch-form">
                <input type="hidden" name="machine_id" value="__all__" class="synced-machine-id" />
                <input type="hidden" name="preset" value="vram_burn" />
                <button
                  type="submit"
                  class="w-full h-full text-left bg-[#07090C]/90 hover:bg-[#0D131A] border border-[#1E293B] hover:border-[#76B900]/70 hover:shadow-[0_0_18px_rgba(118,185,0,0.16)] rounded-xl p-3.5 transition-all duration-200 group"
                >
                  <div class="flex items-center justify-between">
                    <span class="text-sm font-bold text-white group-hover:text-[#00FF66] transition">🔥 VRAM Memory Burn</span>
                  </div>
                  <p class="text-[11px] text-slate-400 mt-1 leading-relaxed">Allocate maximum available GPU memory</p>
                </button>
              </form>

              <button
                type="button"
                id="btn-custom-compute"
                class="w-full h-full text-left bg-[#07090C]/90 hover:bg-[#0D131A] border border-[#1E293B] hover:border-[#76B900]/70 hover:shadow-[0_0_18px_rgba(118,185,0,0.16)] rounded-xl p-3.5 transition-all duration-200 group"
              >
                <div class="flex items-center justify-between">
                  <span class="text-sm font-bold text-white group-hover:text-[#00FF66] transition">⚙️ Custom Compute</span>
                </div>
                <p class="text-[11px] text-slate-400 mt-1 leading-relaxed">Dispatched script test — edit &amp; run below</p>
              </button>
            </div>
          </div>

          <!-- Expanded Code Workspace -->
          <form action="/api/v1/jobs" method="post" id="custom-dispatch-form" class="space-y-4">
            <input type="hidden" name="machine_id" value="__all__" id="custom-machine-id" class="synced-machine-id" />

            <div class="space-y-2">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">Code Workspace (Python / PyTorch / CUDA)</span>
                <div class="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                  <button type="button" data-load-preset="gpu_telemetry" class="px-2 py-0.5 rounded bg-[#07090C] border border-[#1E293B] hover:border-[#76B900] text-slate-300 hover:text-[#76B900] transition">GPU Snapshot</button>
                  <button type="button" data-load-preset="max_gpu" class="px-2 py-0.5 rounded bg-[#07090C] border border-[#1E293B] hover:border-[#76B900] text-slate-300 hover:text-[#76B900] transition">FP32 Matrix</button>
                  <button type="button" data-load-preset="vram_burn" class="px-2 py-0.5 rounded bg-[#07090C] border border-[#1E293B] hover:border-[#76B900] text-slate-300 hover:text-[#76B900] transition">VRAM Burn</button>
                  <button type="button" data-load-preset="max_cpu" class="px-2 py-0.5 rounded bg-[#07090C] border border-[#1E293B] hover:border-[#76B900] text-slate-300 hover:text-[#76B900] transition">CPU Stress</button>
                </div>
              </div>

              <div class="relative flex rounded-lg overflow-hidden border border-[#1E293B] bg-[#07090C] focus-within:border-[#76B900] focus-within:ring-1 focus-within:ring-[#76B900]/30 transition">
                <pre
                  id="editor-gutter"
                  aria-hidden="true"
                  class="hidden sm:block select-none py-4 px-3 text-right font-mono text-xs leading-6 text-slate-600 bg-[#050709] border-r border-[#1E293B]/70 overflow-hidden min-w-[2.75rem]"
                >1</pre>
                <textarea
                  id="custom-code-editor"
                  name="code"
                  spellcheck="false"
                  placeholder="# Write Python / CUDA / PyTorch code to dispatch to the selected GPU node..."
                  class="bg-[#07090C] font-mono text-sm leading-6 text-slate-100 border-0 h-64 md:h-72 w-full p-4 outline-none resize-y"
                >{default_editor_code}</textarea>
              </div>
            </div>

            <button
              type="submit"
              class="bg-[#76B900] hover:bg-[#86D000] text-[#0A0D10] font-bold py-3.5 px-6 rounded-lg w-full transition-all duration-200 shadow-lg shadow-[#76B900]/20 tracking-wide cursor-pointer"
            >
              DISPATCH TO FABRIC [↗]
            </button>
          </form>
        </div>
      </section>
    </main>

    <!-- Bottom Section: Live Worker Executions & Results -->
    <section class="space-y-3">
      <div class="flex items-center justify-between px-1">
        <h2 class="text-xs font-bold tracking-[0.18em] text-slate-300 uppercase">LIVE WORKER EXECUTIONS &amp; RESULTS</h2>
        <span id="executions-summary" class="text-[11px] font-mono text-slate-500">Polling /api/v1/state every 3s</span>
      </div>

      <div class="bg-[#131921]/80 backdrop-blur-md border border-[#1E293B] rounded-2xl overflow-hidden">
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse">
            <thead>
              <tr class="border-b border-[#1E293B] bg-[#07090C]/70 text-[11px] font-mono uppercase tracking-wider text-slate-400">
                <th class="py-3.5 px-4">Job ID</th>
                <th class="py-3.5 px-4">Node</th>
                <th class="py-3.5 px-4">Status</th>
                <th class="py-3.5 px-4">Code / Preset</th>
                <th class="py-3.5 px-4">Output / Telemetry</th>
                <th class="py-3.5 px-4">Completed At</th>
              </tr>
            </thead>
            <tbody id="executions-body" class="divide-y divide-[#1E293B]/70 text-xs">
              <tr>
                <td colspan="6" class="py-8 px-4 text-center text-slate-500 font-mono">
                  No jobs executed yet. Select a Target Node and dispatch a preset or custom script above.
                </td>
              </tr>
            </tbody>
          </table>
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

    function esc(s) {{
      return String(s ?? "").replace(/[&<>"']/g, c => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }}[c]));
    }}

    function estimateTflops(p) {{
      const gpu = String(p.gpu_name || "").toUpperCase();
      const vramMb = Number(p.vram_total_mb || 0);
      if (!gpu || gpu.includes("NO NVIDIA") || gpu.includes("CPU ONLY")) return 0.5;
      const table = [
        ["4090", 82.6], ["4080", 48.7], ["4070 TI", 40.1], ["4070", 29.1],
        ["4060", 15.1], ["4050", 9.0], ["3090", 35.6], ["3080", 29.8],
        ["3070", 20.3], ["3060", 12.7], ["A100", 19.5], ["H100", 67.0],
        ["L4", 30.3], ["T4", 8.1]
      ];
      for (const [token, val] of table) {{
        if (gpu.includes(token)) return val;
      }}
      if (vramMb > 0) return Math.max(4.0, Number(((vramMb / 1024) * 1.5).toFixed(1)));
      return 8.0;
    }}

    function formatHeartbeatInfo(lastSeenIso, isBusy) {{
      const parsed = Date.parse(lastSeenIso);
      if (Number.isNaN(parsed)) {{
        return {{
          age: 9999,
          label: "● STALE (unknown)",
          cls: "bg-red-500/10 text-red-400 border border-red-500/30",
        }};
      }}
      const age = Math.max(0, Math.floor((Date.now() - parsed) / 1000));
      if (age <= 10) {{
        const stateLabel = isBusy ? "BUSY" : "ACTIVE";
        return {{
          age,
          label: `● ${{stateLabel}} (${{age}}s ago)`,
          cls: "bg-[#00FF66]/10 text-[#00FF66] border border-[#00FF66]/30",
        }};
      }}
      if (age <= 45) {{
        return {{
          age,
          label: `● IDLE (${{age}}s ago)`,
          cls: "bg-amber-500/10 text-amber-300 border border-amber-500/30",
        }};
      }}
      return {{
        age,
        label: `● STALE (${{age}}s ago)`,
        cls: "bg-red-500/10 text-red-400 border border-red-500/30",
      }};
    }}

    function osTag(osStr) {{
      const lower = String(osStr || "").toLowerCase();
      if (lower.includes("win")) return "WIN";
      if (lower.includes("darwin") || lower.includes("mac")) return "MAC";
      if (lower.includes("linux")) return "LNX";
      return "OS";
    }}

    function formatGpuSpecLine(p) {{
      const gpu = p.gpu_name || "Unknown GPU";
      if (p.vram_total_mb != null) {{
        const gb = (Number(p.vram_total_mb) / 1024).toFixed(1);
        return `${{gpu}} | ${{gb}} GB VRAM`;
      }}
      return `${{gpu}} | ${{p.ram_total_gb}} GB System RAM`;
    }}

    function formatVramFraction(p) {{
      if (p.vram_total_mb == null) return "N/A";
      const totalGb = Number(p.vram_total_mb) / 1024;
      const freeMb = p.vram_free_mb != null ? Number(p.vram_free_mb) : null;
      let usedMb = p.vram_used_mb != null ? Number(p.vram_used_mb) : null;
      if (usedMb == null && freeMb != null) usedMb = Math.max(0, Number(p.vram_total_mb) - freeMb);
      if (usedMb != null) {{
        return `${{(usedMb / 1024).toFixed(1)}} / ${{totalGb.toFixed(1)}} GB`;
      }}
      return `0.0 / ${{totalGb.toFixed(1)}} GB`;
    }}

    function sparklineSvg(utilPct, isOnline) {{
      const load = Number.isFinite(Number(utilPct)) ? Math.min(100, Math.max(5, Number(utilPct))) : 12;
      const amp = Math.max(3, Math.round((load / 100) * 12));
      const mid = 14;
      const strokeColor = isOnline ? "#00FF66" : "#475569";
      const pts = [
        `0,${{mid}}`,
        `12,${{mid - Math.round(amp * 0.4)}}`,
        `24,${{mid + Math.round(amp * 0.3)}}`,
        `36,${{mid - Math.round(amp * 0.85)}}`,
        `48,${{mid + Math.round(amp * 0.5)}}`,
        `60,${{mid - amp}}`,
        `72,${{mid + Math.round(amp * 0.4)}}`,
        `84,${{mid - Math.round(amp * 0.65)}}`,
        `96,${{mid}}`
      ].join(" ");
      return `
        <svg viewBox="0 0 96 28" class="w-24 h-7 spark-anim shrink-0" fill="none">
          <polyline points="${{pts}}" stroke="${{strokeColor}}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" />
        </svg>
      `;
    }}

    function buildNodeCardHtml(p) {{
      const hb = formatHeartbeatInfo(p.last_seen, p.busy);
      const util = p.gpu_util_pct != null ? Number(p.gpu_util_pct) : (p.cpu_util_pct != null ? Number(p.cpu_util_pct) : 0);
      const utilLabel = p.gpu_util_pct != null ? `${{Number(p.gpu_util_pct).toFixed(0)}}%` : (p.cpu_util_pct != null ? `${{Number(p.cpu_util_pct).toFixed(0)}}% CPU` : "0%");
      const tempLabel = p.gpu_temp_c != null ? `${{Number(p.gpu_temp_c).toFixed(0)}}°C` : "--°C";
      const powerLabel = p.gpu_power_w != null ? `${{Number(p.gpu_power_w).toFixed(0)}}W` : "--W";
      const isSelected = document.getElementById("target-machine-select").value === p.machine_id;
      const borderCls = isSelected ? "border-[#76B900]/80 shadow-[0_0_20px_rgba(118,185,0,0.14)]" : "border-[#1E293B]";

      return `
        <div
          data-machine-id="${{esc(p.machine_id)}}"
          data-last-seen="${{esc(p.last_seen)}}"
          data-busy="${{p.busy ? "1" : "0"}}"
          onclick="selectTargetNode('${{esc(p.machine_id)}}')"
          class="node-card cursor-pointer bg-[#131921]/80 backdrop-blur-md border ${{borderCls}} hover:border-[#76B900]/50 rounded-xl p-4 space-y-3 transition-all duration-200"
        >
          <div class="flex items-start justify-between gap-2">
            <div class="min-w-0">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="font-mono font-bold text-sm text-white truncate">${{esc(p.machine_id)}}</span>
                <span class="px-1.5 py-0.5 text-[10px] font-mono font-semibold rounded bg-[#07090C] text-slate-300 border border-[#1E293B]">${{osTag(p.os)}}</span>
              </div>
              <p class="text-xs text-slate-400 mt-1 truncate">${{esc(formatGpuSpecLine(p))}}</p>
            </div>
            <span class="hb-pill shrink-0 inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold ${{hb.cls}}">
              ${{esc(hb.label)}}
            </span>
          </div>

          <div class="space-y-1.5">
            <div class="flex items-center justify-between text-[11px] font-mono">
              <span class="text-slate-400">LOAD <span class="text-[#00FF66] font-semibold">${{esc(utilLabel)}}</span></span>
              <span class="text-slate-400">VRAM <span class="text-slate-200">${{esc(formatVramFraction(p))}}</span></span>
            </div>
            <div class="w-full h-1.5 bg-[#07090C] rounded-full overflow-hidden border border-[#1E293B]/80">
              <div
                class="h-full bg-gradient-to-r from-[#76B900] to-[#00FF66] transition-all duration-500"
                style="width: ${{Math.min(100, Math.max(2, util))}}%"
              ></div>
            </div>
          </div>

          <div class="flex items-center justify-between pt-1 border-t border-[#1E293B]/60 text-[11px] font-mono text-slate-400">
            <div class="flex items-center gap-3">
              <span>TEMP <strong class="text-slate-200">${{esc(tempLabel)}}</strong></span>
              <span>PWR <strong class="text-slate-200">${{esc(powerLabel)}}</strong></span>
              <span class="hidden sm:inline text-slate-500">${{esc(p.cpu)}}</span>
            </div>
            ${{sparklineSvg(util, hb.age <= 10)}}
          </div>
        </div>
      `;
    }}

    function syncTargetMachineInputs(machineId) {{
      document.querySelectorAll(".synced-machine-id").forEach(input => {{
        input.value = machineId;
      }});
      document.querySelectorAll(".node-card").forEach(card => {{
        const match = card.getAttribute("data-machine-id") === machineId;
        card.classList.toggle("border-[#76B900]/80", match);
        card.classList.toggle("border-[#1E293B]", !match);
      }});
    }}

    function selectTargetNode(machineId) {{
      const sel = document.getElementById("target-machine-select");
      if (Array.from(sel.options).some(o => o.value === machineId)) {{
        sel.value = machineId;
        syncTargetMachineInputs(machineId);
      }}
    }}

    let lastSelectSignature = "";

    function syncNodeSelectOptions(providers) {{
      const sel = document.getElementById("target-machine-select");
      const signature = JSON.stringify(providers.map(p => [p.machine_id, p.gpu_name || ""]));
      if (signature === lastSelectSignature) {{
        syncTargetMachineInputs(sel.value || "__all__");
        return;
      }}
      lastSelectSignature = signature;

      const prev = sel.value || "__all__";
      const opts = ['<option value="__all__">All Available NVIDIA Nodes</option>'];
      providers.forEach(p => {{
        opts.push(`<option value="${{esc(p.machine_id)}}">${{esc(p.machine_id)}} — ${{esc(p.gpu_name || "Worker")}}</option>`);
      }});
      sel.innerHTML = opts.join("");
      if (Array.from(sel.options).some(o => o.value === prev)) {{
        sel.value = prev;
      }} else {{
        sel.value = "__all__";
      }}
      syncTargetMachineInputs(sel.value);
    }}

    function renderClusterBadges(providers, latencyMs) {{
      const active = providers.filter(p => formatHeartbeatInfo(p.last_seen, p.busy).age <= 45).length;
      const totalVramGb = providers.reduce((acc, p) => acc + (Number(p.vram_total_mb || 0) / 1024), 0);
      const totalTflops = providers.reduce((acc, p) => acc + estimateTflops(p), 0);

      document.getElementById("badge-active-nodes").textContent =
        `${{active}} ACTIVE NODE${{active === 1 ? "" : "S"}}`;
      document.getElementById("badge-total-compute").innerHTML =
        `TOTAL COMPUTE: <span class="text-[#76B900] font-semibold">~${{totalTflops.toFixed(1)}} TFLOPS</span>`;
      document.getElementById("badge-total-vram").innerHTML =
        `TOTAL VRAM: <span class="text-white font-semibold">${{totalVramGb.toFixed(1)}} GB</span>`;
      if (latencyMs != null) {{
        document.getElementById("badge-latency").innerHTML =
          `LATENCY: <span class="text-[#00FF66] font-semibold">~${{latencyMs}}ms</span>`;
      }}
      document.getElementById("nodes-count-sub").textContent = `${{providers.length}} registered`;
    }}

    function renderProviders(providers) {{
      const container = document.getElementById("providers-list");
      if (!providers || providers.length === 0) {{
        container.innerHTML = `
          <div id="no-providers-card" class="bg-[#131921]/80 backdrop-blur-md border border-[#1E293B] rounded-xl p-6 text-center space-y-2">
            <div class="text-sm font-semibold text-slate-300">No providers connected yet</div>
            <p class="text-xs text-slate-400">Waiting for worker agent heartbeat. Run <code class="px-1.5 py-0.5 rounded bg-[#07090C] text-[#76B900] border border-[#1E293B]">python agent.py</code> on a GPU node to join the mesh.</p>
          </div>
        `;
        return;
      }}
      container.innerHTML = providers.map(buildNodeCardHtml).join("");
    }}

    function statusBadgeHtml(status) {{
      const upper = String(status || "COMPLETED").toUpperCase();
      if (upper === "COMPLETED") {{
        return `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-[#00FF66]/10 text-[#00FF66] border border-[#00FF66]/30 shadow-[0_0_10px_rgba(0,255,102,0.12)]">● COMPLETED</span>`;
      }}
      if (upper === "RUNNING" || upper === "DISPATCHED" || upper === "QUEUED") {{
        return `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-[#76B900]/15 text-[#76B900] border border-[#76B900]/40 animate-pulse">● ${{esc(upper)}}</span>`;
      }}
      if (upper === "TIMED OUT") {{
        return `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-amber-500/10 text-amber-300 border border-amber-500/30">● TIMED OUT</span>`;
      }}
      return `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-red-500/10 text-red-400 border border-red-500/30">● ${{esc(upper)}}</span>`;
    }}

    function formatTimestamp(isoStr) {{
      if (!isoStr) return "In Progress...";
      const d = new Date(isoStr);
      if (Number.isNaN(d.getTime())) return isoStr;
      return d.toLocaleTimeString([], {{ hour12: false }}) + " UTC";
    }}

    function renderExecutions(activeJobs, completedJobs) {{
      const tbody = document.getElementById("executions-body");
      const active = activeJobs || [];
      const completed = completedJobs || [];
      if (active.length === 0 && completed.length === 0) {{
        tbody.innerHTML = `
          <tr>
            <td colspan="6" class="py-8 px-4 text-center text-slate-500 font-mono">
              No jobs executed yet. Select a Target Node and dispatch a preset or custom script above.
            </td>
          </tr>
        `;
        return;
      }}

      const rows = [];
      active.forEach(j => {{
        rows.push(`
          <tr class="bg-[#0D131A]/70 hover:bg-[#131921] transition">
            <td class="py-3.5 px-4 font-mono font-bold text-[#76B900] align-top">#${{esc(j.job_id)}}</td>
            <td class="py-3.5 px-4 font-mono text-slate-200 align-top whitespace-nowrap">${{esc(j.machine_id)}}</td>
            <td class="py-3.5 px-4 align-top whitespace-nowrap">${{statusBadgeHtml(j.status || "RUNNING")}}</td>
            <td class="py-3.5 px-4 align-top max-w-xs">
              <div class="text-slate-300 font-semibold mb-1">${{esc(j.preset_label || "Compute Job")}}</div>
              <pre class="font-mono text-[11px] text-slate-500 bg-[#07090C] border border-[#1E293B] rounded p-2 max-h-24 overflow-auto whitespace-pre-wrap">${{esc(j.code)}}</pre>
            </td>
            <td class="py-3.5 px-4 align-top max-w-md">
              <pre class="font-mono text-[11px] text-[#76B900] bg-[#07090C] border border-[#1E293B] rounded p-2.5 whitespace-pre-wrap">${{esc(j.progress_note || "Executing...")}}</pre>
            </td>
            <td class="py-3.5 px-4 font-mono text-slate-400 align-top whitespace-nowrap">Live</td>
          </tr>
        `);
      }});

      completed.forEach(j => {{
        rows.push(`
          <tr class="hover:bg-[#1A222D]/40 transition">
            <td class="py-3.5 px-4 font-mono font-bold text-slate-300 align-top">#${{esc(j.job_id)}}</td>
            <td class="py-3.5 px-4 font-mono text-slate-200 align-top whitespace-nowrap">${{esc(j.machine_id)}}</td>
            <td class="py-3.5 px-4 align-top whitespace-nowrap">${{statusBadgeHtml(j.status || "COMPLETED")}}</td>
            <td class="py-3.5 px-4 align-top max-w-xs">
              <div class="text-slate-300 font-semibold mb-1">${{esc(j.preset_label || "Compute Job")}}</div>
              <pre class="font-mono text-[11px] text-slate-400 bg-[#07090C] border border-[#1E293B] rounded p-2 max-h-28 overflow-auto whitespace-pre-wrap">${{esc(j.code)}}</pre>
            </td>
            <td class="py-3.5 px-4 align-top max-w-lg">
              <pre class="font-mono text-[11px] text-slate-200 bg-[#07090C] border border-[#1E293B] rounded p-2.5 max-h-40 overflow-auto whitespace-pre-wrap">${{esc(j.output)}}</pre>
            </td>
            <td class="py-3.5 px-4 font-mono text-slate-400 align-top whitespace-nowrap">${{esc(formatTimestamp(j.completed_at))}}</td>
          </tr>
        `);
      }});

      tbody.innerHTML = rows.join("");
    }}

    function updateHeartbeatTickers() {{
      document.querySelectorAll(".node-card[data-last-seen]").forEach(card => {{
        const hb = formatHeartbeatInfo(
          card.getAttribute("data-last-seen"),
          card.getAttribute("data-busy") === "1"
        );
        const pill = card.querySelector(".hb-pill");
        if (pill) {{
          pill.className = `hb-pill shrink-0 inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold ${{hb.cls}}`;
          pill.textContent = hb.label;
        }}
      }});
    }}

    function updateEditorGutter() {{
      const editor = document.getElementById("custom-code-editor");
      const gutter = document.getElementById("editor-gutter");
      if (!editor || !gutter) return;
      const lines = editor.value.split("\\n").length;
      let nums = "";
      for (let i = 1; i <= lines; i++) nums += i + (i < lines ? "\\n" : "");
      gutter.textContent = nums || "1";
      gutter.scrollTop = editor.scrollTop;
    }}

    async function refreshState() {{
      const t0 = performance.now();
      try {{
        const res = await fetch("/api/v1/state");
        if (!res.ok) return;
        const latencyMs = Math.max(1, Math.round(performance.now() - t0));
        const data = await res.json();
        const providers = data.providers || [];
        renderClusterBadges(providers, latencyMs);
        renderProviders(providers);
        syncNodeSelectOptions(providers);
        renderExecutions(data.active_jobs || [], data.completed_jobs || []);
      }} catch (_) {{}}
    }}

    // Bind interactive controls without disturbing textarea state on background polls
    document.getElementById("target-machine-select").addEventListener("change", (e) => {{
      syncTargetMachineInputs(e.target.value);
    }});

    document.getElementById("btn-custom-compute").addEventListener("click", () => {{
      const editor = document.getElementById("custom-code-editor");
      if (!editor.value.trim() && PRESETS.gpu_telemetry) {{
        editor.value = PRESETS.gpu_telemetry.code;
        updateEditorGutter();
      }}
      editor.focus();
      editor.scrollIntoView({{ behavior: "smooth", block: "center" }});
    }});

    document.querySelectorAll("[data-load-preset]").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const key = btn.getAttribute("data-load-preset");
        if (PRESETS[key]) {{
          const editor = document.getElementById("custom-code-editor");
          editor.value = PRESETS[key].code;
          updateEditorGutter();
          editor.focus();
        }}
      }});
    }});

    const editorEl = document.getElementById("custom-code-editor");
    editorEl.addEventListener("input", updateEditorGutter);
    editorEl.addEventListener("scroll", () => {{
      const gutter = document.getElementById("editor-gutter");
      if (gutter) gutter.scrollTop = editorEl.scrollTop;
    }});

    // Initial render
    renderClusterBadges(INITIAL_STATE.providers || [], null);
    renderProviders(INITIAL_STATE.providers || []);
    syncNodeSelectOptions(INITIAL_STATE.providers || []);
    renderExecutions(INITIAL_STATE.active_jobs || [], INITIAL_STATE.completed_jobs || []);
    updateEditorGutter();

    setInterval(updateHeartbeatTickers, 1000);
    setInterval(refreshState, 3000);
    refreshState();
  </script>
</body>
</html>
"""
