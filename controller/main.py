import html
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
        "label": "Max GPU + VRAM Stress (CUDA)",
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
    """Return (age_seconds, badge_text, css_state_class) from ISO last_seen timestamp."""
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


def _fmt_vram_html(p: dict) -> str:
    total = p.get("vram_total_mb")
    free = p.get("vram_free_mb")
    used = p.get("vram_used_mb")
    if total is None:
        return "N/A"
    if used is None and free is not None:
        used = round(max(0.0, float(total) - float(free)), 1)
    if used is not None and free is not None:
        return f"Used: {used:.0f} MB<br>Free: {free:.0f} / {total:.0f} MB"
    return f"Free: {free if free is not None else 'N/A'} / {total:.0f} MB"


def _fmt_telemetry_html(p: dict) -> str:
    parts: list[str] = []
    if p.get("gpu_util_pct") is not None:
        parts.append(f"GPU: <strong>{p['gpu_util_pct']}%</strong>")
    if p.get("gpu_temp_c") is not None:
        parts.append(f"Temp: {p['gpu_temp_c']} C")
    if p.get("gpu_power_w") is not None:
        parts.append(f"Power: {p['gpu_power_w']} W")
    if p.get("cpu_util_pct") is not None:
        parts.append(f"CPU: {p['cpu_util_pct']}%")
    return "<br>".join(parts) if parts else "CPU-only / Idle"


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
    global JOB_COUNTER
    selected_code = PRESETS[preset]["code"] if preset in PRESETS else code
    job = {
        "job_id": JOB_COUNTER,
        "machine_id": machine_id,
        "code": selected_code,
        "status": "Queued",
        "progress_note": "Waiting for worker heartbeat...",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    JOB_COUNTER += 1
    PENDING_JOBS.append(job)
    ACTIVE_JOBS[job["job_id"]] = job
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


@app.get("/", response_class=HTMLResponse)
def dashboard():
    default_box_code = html.escape(PRESETS["max_gpu"]["code"])
    provider_rows = ""
    for raw_p in PROVIDERS.values():
        p = enrich_provider(raw_p)
        mid = html.escape(p["machine_id"])
        busy_badge = ' <span class="badge-busy">Busy</span>' if p.get("busy") else ""
        provider_rows += f"""
        <tr data-machine-id="{mid}">
          <td data-col="machine"><strong>{mid}</strong>{busy_badge}</td>
          <td data-col="os">{html.escape(p['os'])}</td>
          <td data-col="cpu">{html.escape(p['cpu'])}</td>
          <td data-col="ram">{p['ram_total_gb']} GB</td>
          <td data-col="gpu">{html.escape(p['gpu_name'])}</td>
          <td data-col="vram">{_fmt_vram_html(p)}</td>
          <td data-col="telemetry">{_fmt_telemetry_html(p)}</td>
          <td data-col="heartbeat" class="hb-cell" data-last-seen="{html.escape(p['last_seen'])}">
            <span class="hb-badge {p['heartbeat_class']}">{html.escape(p['heartbeat_label'])}</span>
          </td>
          <td data-col="actions">
            <div style="margin-bottom:8px;">
              <form action="/api/v1/jobs" method="post" style="display:inline;">
                <input type="hidden" name="machine_id" value="{mid}">
                <input type="hidden" name="preset" value="max_gpu">
                <button type="submit">1. Max GPU + VRAM Stress</button>
              </form>
              <form action="/api/v1/jobs" method="post" style="display:inline;">
                <input type="hidden" name="machine_id" value="{mid}">
                <input type="hidden" name="preset" value="max_cpu">
                <button type="submit">2. Max Multi-Core CPU Stress</button>
              </form>
              <form action="/api/v1/jobs" method="post" style="display:inline;">
                <input type="hidden" name="machine_id" value="{mid}">
                <input type="hidden" name="preset" value="gpu_telemetry">
                <button type="submit">3. GPU Snapshot</button>
              </form>
            </div>
            <form action="/api/v1/jobs" method="post">
              <input type="hidden" name="machine_id" value="{mid}">
              <textarea name="code" rows="6" cols="54" style="font-family:monospace; font-size:12px;">{default_box_code}</textarea><br>
              <button type="submit" style="margin-top:4px;">Run Custom Code on Node</button>
            </form>
          </td>
        </tr>
        """

    if not provider_rows:
        provider_rows = "<tr id='no-providers-row'><td colspan='9'>No provider connected yet. Waiting for agent heartbeat...</td></tr>"

    active_rows = ""
    for j in ACTIVE_JOBS.values():
        active_rows += f"""
        <tr>
          <td>#{j['job_id']}</td>
          <td>{html.escape(j['machine_id'])}</td>
          <td><strong>{html.escape(j['status'])}</strong></td>
          <td>{html.escape(j['progress_note'])}</td>
        </tr>
        """
    if not active_rows:
        active_rows = "<tr><td colspan='4'>No active or queued jobs right now.</td></tr>"

    job_rows = ""
    for j in COMPLETED_JOBS[:15]:
        status_text = html.escape(j.get("status", "Completed"))
        job_rows += f"""
        <tr>
          <td>#{j['job_id']}</td>
          <td>{html.escape(j['machine_id'])}</td>
          <td><strong>{status_text}</strong></td>
          <td><pre style="margin:0; white-space:pre-wrap; font-size:12px;">{html.escape(j['code'])}</pre></td>
          <td><pre style="margin:0; white-space:pre-wrap; font-size:12px; background:#f8f9fa; padding:8px;">{html.escape(j['output'])}</pre></td>
          <td>{html.escape(j['completed_at'])}</td>
        </tr>
        """

    if not job_rows:
        job_rows = "<tr><td colspan='6'>No completed runs yet. Click any stress button or run custom code above.</td></tr>"

    return f"""
    <html>
      <head>
        <title>GPU Fabric Prototype</title>
        <style>
          body {{ font-family: -apple-system, sans-serif; margin: 28px; }}
          table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; }}
          th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; vertical-align: top; }}
          th {{ background: #f4f4f4; }}
          button {{ padding: 6px 10px; margin: 2px 2px 2px 0; cursor: pointer; }}
          .hb-badge {{ display: inline-block; padding: 3px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; white-space: nowrap; }}
          .hb-online {{ background: #e6f4ea; color: #137333; }}
          .hb-idle {{ background: #fef7e0; color: #b06000; }}
          .hb-stale {{ background: #fce8e6; color: #c5221f; }}
          .badge-busy {{ display: inline-block; padding: 2px 6px; border-radius: 8px; font-size: 11px; background: #e8f0fe; color: #1967d2; margin-left: 4px; }}
        </style>
      </head>
      <body>
        <h2>GPU Fabric — Prototype Controller</h2>
        <table>
          <thead>
            <tr>
              <th>Machine ID</th><th>OS</th><th>CPU</th><th>RAM</th>
              <th>GPU</th><th>VRAM</th><th>Live Telemetry</th><th>Heartbeat</th><th>Stress Presets &amp; Custom Code</th>
            </tr>
          </thead>
          <tbody id="providers-body">
            {provider_rows}
          </tbody>
        </table>

        <h3>Active / Queued Jobs</h3>
        <table>
          <thead>
            <tr>
              <th>Job ID</th><th>Node</th><th>Status</th><th>Live Progress</th>
            </tr>
          </thead>
          <tbody id="active-body">
            {active_rows}
          </tbody>
        </table>

        <h3>Completed Executions (Worker Output)</h3>
        <table>
          <thead>
            <tr>
              <th>Job ID</th><th>Node</th><th>Result</th><th>Dispatched Code</th><th>Output Returned from Worker</th><th>Completed At</th>
            </tr>
          </thead>
          <tbody id="completed-body">
            {job_rows}
          </tbody>
        </table>

        <script>
          const DEFAULT_CUSTOM_CODE = {json_code_literal(PRESETS["max_gpu"]["code"])};

          function esc(s) {{
            return String(s ?? "").replace(/[&<>"']/g, c => ({{
              "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
            }}[c]));
          }}

          function formatHeartbeat(lastSeenIso) {{
            const parsed = Date.parse(lastSeenIso);
            if (Number.isNaN(parsed)) {{
              return {{ text: "Offline / Stale (unknown)", cls: "hb-stale" }};
            }}
            const age = Math.max(0, Math.floor((Date.now() - parsed) / 1000));
            if (age <= 10) return {{ text: `Online (${{age}}s ago)`, cls: "hb-online" }};
            if (age <= 45) return {{ text: `Idle (${{age}}s ago)`, cls: "hb-idle" }};
            return {{ text: `Offline / Stale (${{age}}s ago)`, cls: "hb-stale" }};
          }}

          function updateHeartbeatAges() {{
            document.querySelectorAll("#providers-body .hb-cell[data-last-seen]").forEach(cell => {{
              const info = formatHeartbeat(cell.getAttribute("data-last-seen"));
              cell.innerHTML = `<span class="hb-badge ${{info.cls}}">${{esc(info.text)}}</span>`;
            }});
          }}

          function formatVramHtml(p) {{
            if (p.vram_total_mb == null) return "N/A";
            const total = Number(p.vram_total_mb);
            const free = p.vram_free_mb != null ? Number(p.vram_free_mb) : null;
            let used = p.vram_used_mb != null ? Number(p.vram_used_mb) : null;
            if (used == null && free != null) used = Math.max(0, total - free);
            if (used != null && free != null) {{
              return `Used: ${{used.toFixed(0)}} MB<br>Free: ${{free.toFixed(0)}} / ${{total.toFixed(0)}} MB`;
            }}
            return `Free: ${{free != null ? free.toFixed(0) : "N/A"}} / ${{total.toFixed(0)}} MB`;
          }}

          function formatTelemetryHtml(p) {{
            const parts = [];
            if (p.gpu_util_pct != null) parts.push(`GPU: <strong>${{esc(p.gpu_util_pct)}}%</strong>`);
            if (p.gpu_temp_c != null) parts.push(`Temp: ${{esc(p.gpu_temp_c)}} C`);
            if (p.gpu_power_w != null) parts.push(`Power: ${{esc(p.gpu_power_w)}} W`);
            if (p.cpu_util_pct != null) parts.push(`CPU: ${{esc(p.cpu_util_pct)}}%`);
            return parts.length ? parts.join("<br>") : "CPU-only / Idle";
          }}

          function buildProviderRow(p) {{
            const tr = document.createElement("tr");
            tr.setAttribute("data-machine-id", p.machine_id);
            const mid = esc(p.machine_id);
            const busyBadge = p.busy ? ' <span class="badge-busy">Busy</span>' : "";
            const hb = formatHeartbeat(p.last_seen);
            tr.innerHTML = `
              <td data-col="machine"><strong>${{mid}}</strong>${{busyBadge}}</td>
              <td data-col="os">${{esc(p.os)}}</td>
              <td data-col="cpu">${{esc(p.cpu)}}</td>
              <td data-col="ram">${{esc(p.ram_total_gb)}} GB</td>
              <td data-col="gpu">${{esc(p.gpu_name)}}</td>
              <td data-col="vram">${{formatVramHtml(p)}}</td>
              <td data-col="telemetry">${{formatTelemetryHtml(p)}}</td>
              <td data-col="heartbeat" class="hb-cell" data-last-seen="${{esc(p.last_seen)}}">
                <span class="hb-badge ${{hb.cls}}">${{esc(hb.text)}}</span>
              </td>
              <td data-col="actions">
                <div style="margin-bottom:8px;">
                  <form action="/api/v1/jobs" method="post" style="display:inline;">
                    <input type="hidden" name="machine_id" value="${{mid}}">
                    <input type="hidden" name="preset" value="max_gpu">
                    <button type="submit">1. Max GPU + VRAM Stress</button>
                  </form>
                  <form action="/api/v1/jobs" method="post" style="display:inline;">
                    <input type="hidden" name="machine_id" value="${{mid}}">
                    <input type="hidden" name="preset" value="max_cpu">
                    <button type="submit">2. Max Multi-Core CPU Stress</button>
                  </form>
                  <form action="/api/v1/jobs" method="post" style="display:inline;">
                    <input type="hidden" name="machine_id" value="${{mid}}">
                    <input type="hidden" name="preset" value="gpu_telemetry">
                    <button type="submit">3. GPU Snapshot</button>
                  </form>
                </div>
                <form action="/api/v1/jobs" method="post">
                  <input type="hidden" name="machine_id" value="${{mid}}">
                  <textarea name="code" rows="6" cols="54" style="font-family:monospace; font-size:12px;">${{esc(DEFAULT_CUSTOM_CODE)}}</textarea><br>
                  <button type="submit" style="margin-top:4px;">Run Custom Code on Node</button>
                </form>
              </td>
            `;
            return tr;
          }}

          function syncProviders(providers) {{
            const tbody = document.getElementById("providers-body");
            if (!providers || providers.length === 0) {{
              if (!document.getElementById("no-providers-row")) {{
                tbody.innerHTML = "<tr id='no-providers-row'><td colspan='9'>No provider connected yet. Waiting for agent heartbeat...</td></tr>";
              }}
              return;
            }}

            const placeholder = document.getElementById("no-providers-row");
            if (placeholder) placeholder.remove();

            providers.forEach(p => {{
              const existing = Array.from(tbody.children).find(
                row => row.getAttribute("data-machine-id") === p.machine_id
              );
              if (!existing) {{
                tbody.appendChild(buildProviderRow(p));
                return;
              }}

              // Update only metadata, telemetry, and heartbeat cells so textarea edits are never reset.
              const busyBadge = p.busy ? ' <span class="badge-busy">Busy</span>' : "";
              existing.querySelector('[data-col="machine"]').innerHTML = `<strong>${{esc(p.machine_id)}}</strong>${{busyBadge}}`;
              existing.querySelector('[data-col="os"]').textContent = p.os ?? "";
              existing.querySelector('[data-col="cpu"]').textContent = p.cpu ?? "";
              existing.querySelector('[data-col="ram"]').textContent = `${{p.ram_total_gb}} GB`;
              existing.querySelector('[data-col="gpu"]').textContent = p.gpu_name ?? "";
              existing.querySelector('[data-col="vram"]').innerHTML = formatVramHtml(p);
              existing.querySelector('[data-col="telemetry"]').innerHTML = formatTelemetryHtml(p);
              const hbCell = existing.querySelector('[data-col="heartbeat"]');
              hbCell.setAttribute("data-last-seen", p.last_seen ?? "");
              const hb = formatHeartbeat(p.last_seen);
              hbCell.innerHTML = `<span class="hb-badge ${{hb.cls}}">${{esc(hb.text)}}</span>`;
            }});
          }}

          async function refreshTables() {{
            try {{
              const res = await fetch("/api/v1/state");
              if (!res.ok) return;
              const data = await res.json();

              syncProviders(data.providers || []);

              const activeBody = document.getElementById("active-body");
              if (!data.active_jobs || data.active_jobs.length === 0) {{
                activeBody.innerHTML = "<tr><td colspan='4'>No active or queued jobs right now.</td></tr>";
              }} else {{
                activeBody.innerHTML = data.active_jobs.map(j => `
                  <tr>
                    <td>#${{esc(j.job_id)}}</td>
                    <td>${{esc(j.machine_id)}}</td>
                    <td><strong>${{esc(j.status)}}</strong></td>
                    <td>${{esc(j.progress_note)}}</td>
                  </tr>
                `).join("");
              }}

              const completedBody = document.getElementById("completed-body");
              if (!data.completed_jobs || data.completed_jobs.length === 0) {{
                completedBody.innerHTML = "<tr><td colspan='6'>No completed runs yet. Click any stress button or run custom code above.</td></tr>";
              }} else {{
                completedBody.innerHTML = data.completed_jobs.map(j => `
                  <tr>
                    <td>#${{esc(j.job_id)}}</td>
                    <td>${{esc(j.machine_id)}}</td>
                    <td><strong>${{esc(j.status || "Completed")}}</strong></td>
                    <td><pre style="margin:0; white-space:pre-wrap; font-size:12px;">${{esc(j.code)}}</pre></td>
                    <td><pre style="margin:0; white-space:pre-wrap; font-size:12px; background:#f8f9fa; padding:8px;">${{esc(j.output)}}</pre></td>
                    <td>${{esc(j.completed_at)}}</td>
                  </tr>
                `).join("");
              }}
            }} catch (_) {{}}
          }}

          setInterval(updateHeartbeatAges, 1000);
          setInterval(refreshTables, 3000);
        </script>
      </body>
    </html>
    """


def json_code_literal(code: str) -> str:
    """Safely serialize Python code string into an inline JS string literal."""
    import json
    return json.dumps(code).replace("</", "<\\/")
