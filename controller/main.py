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

PRESETS: dict[str, dict[str, str]] = {
    "max_gpu": {
        "label": "Max GPU + VRAM Stress (CUDA)",
        "code": """import subprocess, time, platform

print(f"Node: {platform.node()}")
try:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in PyTorch")

    dev = torch.cuda.get_device_name(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"GPU: {dev} | Free VRAM: {free_b / (1024**2):.0f} MB / {total_b / (1024**2):.0f} MB")

    target_bytes = int(free_b * 0.70)
    side = int((target_bytes / (3 * 4)) ** 0.5)
    side = max(2048, (side // 256) * 256)

    a = torch.randn((side, side), device="cuda", dtype=torch.float32)
    b = torch.randn((side, side), device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()

    for r in range(1, 6):
        t0 = time.time()
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000
        gflops = (2 * (side ** 3)) / (ms / 1000) / 1e9
        print(f"Round {r}/5 | Matrix {side}x{side} | {ms:.1f} ms | {gflops:.1f} GFLOPS")

    snap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"Peak Telemetry (Util, VRAM Used, Total, Temp): {snap}")
    del a, b, c
    torch.cuda.empty_cache()
except Exception as e:
    print(f"CUDA Stress Fallback ({e})")
    snap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"nvidia-smi: {snap}")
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
    print(f"Completed {sum(results):,} ops across {cores} cores in {elapsed:.2f}s")
    print(f"Post-Load CPU: {psutil.cpu_percent(interval=0.5)}% | RAM Used: {psutil.virtual_memory().percent}%")
""",
    },
    "gpu_telemetry": {
        "label": "Live GPU & Hardware Snapshot",
        "code": """import subprocess, platform, psutil

print(f"Host: {platform.node()} | OS: {platform.system()} {platform.release()}")
print(f"CPU Load: {psutil.cpu_percent(interval=0.5)}% | RAM: {psutil.virtual_memory().used / (1024**3):.1f} / {psutil.virtual_memory().total / (1024**3):.1f} GB")
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv"],
    text=True,
).strip()
print(out)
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


@app.post("/api/v1/heartbeat")
def heartbeat(data: HeartbeatPayload):
    PROVIDERS[data.machine_id] = {
        **data.model_dump(),
        "last_seen": datetime.now(timezone.utc).isoformat(),
    }

    job_to_send = None
    for idx, job in enumerate(PENDING_JOBS):
        if job["machine_id"] == data.machine_id:
            job_to_send = PENDING_JOBS.pop(idx)
            job_to_send["status"] = "Dispatched"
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
    return {"status": "received", "job_id": result.job_id}


@app.get("/api/v1/providers")
def list_providers():
    return {"providers": list(PROVIDERS.values())}


@app.get("/api/v1/state")
def get_state():
    return JSONResponse({
        "providers": list(PROVIDERS.values()),
        "active_jobs": list(ACTIVE_JOBS.values()),
        "completed_jobs": COMPLETED_JOBS[:15],
    })


@app.get("/", response_class=HTMLResponse)
def dashboard():
    provider_rows = ""
    for p in PROVIDERS.values():
        mid = html.escape(p["machine_id"])
        default_box_code = html.escape(PRESETS["max_gpu"]["code"])
        provider_rows += f"""
        <tr>
          <td><strong>{mid}</strong></td>
          <td>{html.escape(p['os'])}</td>
          <td>{html.escape(p['cpu'])}</td>
          <td>{p['ram_total_gb']} GB</td>
          <td>{html.escape(p['gpu_name'])}</td>
          <td>{p.get('vram_free_mb', 'N/A')} / {p.get('vram_total_mb', 'N/A')} MB</td>
          <td class="last-seen">{html.escape(p['last_seen'])}</td>
          <td>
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
              <button type="submit" style="margin-top:4px;">Run Custom Code on Slave</button>
            </form>
          </td>
        </tr>
        """

    if not provider_rows:
        provider_rows = "<tr><td colspan='8'>No provider connected yet. Waiting for agent heartbeat...</td></tr>"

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
        job_rows += f"""
        <tr>
          <td>#{j['job_id']}</td>
          <td>{html.escape(j['machine_id'])}</td>
          <td><pre style="margin:0; white-space:pre-wrap; font-size:12px;">{html.escape(j['code'])}</pre></td>
          <td><pre style="margin:0; white-space:pre-wrap; font-size:12px; background:#f8f9fa; padding:8px;">{html.escape(j['output'])}</pre></td>
          <td>{html.escape(j['completed_at'])}</td>
        </tr>
        """

    if not job_rows:
        job_rows = "<tr><td colspan='5'>No completed runs yet. Click any stress button or run custom code above.</td></tr>"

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
        </style>
      </head>
      <body>
        <h2>GPU Fabric — Prototype Controller (MacBook Air M3)</h2>
        <table>
          <tr>
            <th>Machine ID</th><th>OS</th><th>CPU</th><th>RAM</th>
            <th>GPU</th><th>VRAM (Free/Total)</th><th>Last Seen</th><th>Stress Presets &amp; Custom Code</th>
          </tr>
          <tbody id="providers-body">
            {provider_rows}
          </tbody>
        </table>

        <h3>Active / Queued Jobs</h3>
        <table>
          <tr>
            <th>Job ID</th><th>Node</th><th>Status</th><th>Live Progress</th>
          </tr>
          <tbody id="active-body">
            {active_rows}
          </tbody>
        </table>

        <h3>Completed Executions (Slave Output)</h3>
        <table>
          <tr>
            <th>Job ID</th><th>Node</th><th>Dispatched Code</th><th>Output Returned from Slave</th><th>Completed At</th>
          </tr>
          <tbody id="completed-body">
            {job_rows}
          </tbody>
        </table>

        <script>
          function esc(s) {{
            return String(s ?? "").replace(/[&<>"']/g, c => ({{
              "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
            }}[c]));
          }}

          async function refreshTables() {{
            if (document.activeElement && document.activeElement.tagName === "TEXTAREA") {{
              return;
            }}
            try {{
              const res = await fetch("/api/v1/state");
              if (!res.ok) return;
              const data = await res.json();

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
                completedBody.innerHTML = "<tr><td colspan='5'>No completed runs yet. Click any stress button or run custom code above.</td></tr>";
              }} else {{
                completedBody.innerHTML = data.completed_jobs.map(j => `
                  <tr>
                    <td>#${{esc(j.job_id)}}</td>
                    <td>${{esc(j.machine_id)}}</td>
                    <td><pre style="margin:0; white-space:pre-wrap; font-size:12px;">${{esc(j.code)}}</pre></td>
                    <td><pre style="margin:0; white-space:pre-wrap; font-size:12px; background:#f8f9fa; padding:8px;">${{esc(j.output)}}</pre></td>
                    <td>${{esc(j.completed_at)}}</td>
                  </tr>
                `).join("");
              }}
            }} catch (_) {{}}
          }}

          setInterval(refreshTables, 3000);
        </script>
      </body>
    </html>
    """