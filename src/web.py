"""Mobile-friendly Cloud Run web uploader & DRS replay server for roboUmpire."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

BUCKET_NAME = os.environ.get("BUCKET_NAME", "")
LOCAL_DATA_DIR = Path(os.environ.get("LOCAL_DATA_DIR", str(Path(__file__).resolve().parent.parent / "local_jobs")))
PASSCODE = os.environ.get("ROBOUMPIRE_PASSCODE", "")

app = FastAPI(title="roboUmpire Cloud")

_storage_client = None


def _is_local() -> bool:
    return not bool(BUCKET_NAME)


def _local_job_dir(job_id: str) -> Path:
    d = LOCAL_DATA_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_bucket():
    global _storage_client
    if not BUCKET_NAME:
        raise HTTPException(status_code=500, detail="BUCKET_NAME environment variable is not configured.")
    if _storage_client is None:
        from google.cloud import storage

        _storage_client = storage.Client()
    return _storage_client.bucket(BUCKET_NAME)


def _signed_url(blob, method: str = "GET", content_type: str | None = None, minutes: int = 30) -> str:
    import google.auth
    import google.auth.transport.requests

    creds, _ = google.auth.default()
    auth_req = google.auth.transport.requests.Request()
    creds.refresh(auth_req)

    kwargs = {
        "version": "v4",
        "expiration": timedelta(minutes=minutes),
        "method": method,
    }
    if content_type:
        kwargs["content_type"] = content_type

    # On Cloud Run / GCE, credentials don't carry a local private key;
    # passing service_account_email + access_token signs via IAM signBlob.
    sa_email = getattr(creds, "service_account_email", None)
    if sa_email and sa_email != "default":
        kwargs["service_account_email"] = sa_email
        kwargs["access_token"] = creds.token

    return blob.generate_signed_url(**kwargs)


def _check_passcode(code: str | None) -> None:
    if PASSCODE and code != PASSCODE:
        raise HTTPException(status_code=401, detail="Invalid passcode.")


def _validate_job_id(job_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")


class UploadUrlRequest(BaseModel):
    filename: str = "video.mp4"
    content_type: str = "video/mp4"
    passcode: str | None = None


class ProcessRequest(BaseModel):
    batter: str = Field(default="rhb", pattern="^(rhb|lhb)$")
    distance_ft: float = Field(default=23.0, ge=5.0, le=80.0)
    stump_in: float = Field(default=31.0, ge=6.0, le=40.0)
    passcode: str | None = None


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>roboUmpire — Cloud DRS</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #101218; color: #eef1f7; font-family: system-ui, -apple-system, sans-serif; padding: 20px 16px 48px; }
  .wrap { max-width: 560px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 24px; }
  .sub { color: #9aa5be; font-size: 14px; margin: 0 0 20px; }
  .card { background: #181c26; border: 1px solid #2b3042; border-radius: 14px; padding: 18px; margin-bottom: 18px; }
  label { display: block; font-size: 13px; color: #b7c0d4; margin-bottom: 6px; font-weight: 600; }
  input[type=file], input[type=number], input[type=password], select {
    width: 100%; background: #10131b; color: #eef1f7; border: 1px solid #32384c;
    border-radius: 8px; padding: 10px 12px; font-size: 15px; margin-bottom: 14px;
  }
  .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  button.primary {
    width: 100%; background: #2c6bed; color: #fff; border: none; border-radius: 10px;
    padding: 13px; font-size: 16px; font-weight: 700; cursor: pointer;
  }
  button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
  .progress-wrap { display: none; margin-top: 14px; }
  .bar-bg { background: #10131b; border-radius: 8px; height: 10px; overflow: hidden; border: 1px solid #2b3042; }
  .bar-fill { background: #2c6bed; height: 100%; width: 0%; transition: width 0.15s; }
  .status { margin-top: 8px; font-size: 13px; color: #b7c0d4; }
  pre.log {
    background: #0c0e14; border: 1px solid #242938; border-radius: 8px; padding: 10px;
    font-size: 12px; color: #9aa5be; max-height: 200px; overflow-y: auto; white-space: pre-wrap; margin: 10px 0 0;
  }
  .sessions h2 { margin: 0 0 10px; font-size: 16px; }
  .sess-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 10px 12px; background: #10131b; border: 1px solid #262c3d; border-radius: 8px;
    margin-bottom: 8px; text-decoration: none; color: #eef1f7; font-size: 14px;
  }
  .sess-item:hover { border-color: #4f86f7; }
  .pill { background: #24304a; color: #8db4ff; padding: 3px 8px; border-radius: 6px; font-size: 12px; font-weight: 600; }
  .err { color: #ff6b6b; }
</style>
</head>
<body>
<div class="wrap">
  <h1>roboUmpire</h1>
  <p class="sub">Upload a 60 fps hallway cricket video to generate slow-mo Hawk-Eye &amp; DRS LBW replays.</p>

  <div class="card">
    <label for="file">Cricket Video (MP4 / MOV)</label>
    <input type="file" id="file" accept="video/*" />

    <div class="row">
      <div>
        <label for="batter">Batter</label>
        <select id="batter">
          <option value="rhb">RHB</option>
          <option value="lhb">LHB</option>
        </select>
      </div>
      <div>
        <label for="dist">Distance (ft)</label>
        <input type="number" id="dist" value="23" step="0.5" min="5" max="80" />
      </div>
      <div>
        <label for="stump">Stumps (in)</label>
        <input type="number" id="stump" value="31" step="0.5" min="6" max="40" />
      </div>
    </div>

    __PASSCODE_FIELD__

    <button class="primary" id="goBtn">Upload &amp; Analyze</button>

    <div class="progress-wrap" id="progWrap">
      <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
      <div class="status" id="statusTxt">Starting...</div>
      <pre class="log" id="logBox"></pre>
    </div>
  </div>

  <div class="card sessions">
    <h2>Recent Replays</h2>
    <div id="sessList" class="status">Loading...</div>
  </div>
</div>

<script>
const fileEl = document.getElementById('file');
const goBtn = document.getElementById('goBtn');
const progWrap = document.getElementById('progWrap');
const barFill = document.getElementById('barFill');
const statusTxt = document.getElementById('statusTxt');
const logBox = document.getElementById('logBox');
const passEl = document.getElementById('passcode');

function setStatus(msg, isErr) {
  statusTxt.textContent = msg;
  statusTxt.className = isErr ? 'status err' : 'status';
}

function appendLog(line) {
  logBox.textContent += line + '\\n';
  logBox.scrollTop = logBox.scrollHeight;
}

async function loadSessions() {
  const el = document.getElementById('sessList');
  try {
    const r = await fetch('/api/sessions');
    const data = await r.json();
    if (!data.sessions || data.sessions.length === 0) {
      el.textContent = 'No replays yet. Upload your first video above!';
      return;
    }
    el.innerHTML = '';
    data.sessions.forEach(s => {
      const a = document.createElement('a');
      a.className = 'sess-item';
      a.href = `/jobs/${s.job_id}/viewer.html`;
      a.innerHTML = `<span>${s.job_id}</span><span class="pill">${s.deliveries} deliveries</span>`;
      el.appendChild(a);
    });
  } catch (e) {
    el.textContent = 'Could not load recent replays.';
  }
}

function putFile(url, file, contentType, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('PUT', url, true);
    xhr.setRequestHeader('Content-Type', contentType);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100));
    };
    xhr.onload = () => (xhr.status >= 200 && xhr.status < 300)
      ? resolve()
      : reject(new Error(`Upload failed (${xhr.status})`));
    xhr.onerror = () => reject(new Error('Network error during upload'));
    xhr.send(file);
  });
}

goBtn.onclick = async () => {
  const file = fileEl.files[0];
  if (!file) { alert('Please choose a video file first.'); return; }

  goBtn.disabled = true;
  progWrap.style.display = 'block';
  barFill.style.width = '0%';
  logBox.textContent = '';

  const passcode = passEl ? passEl.value : null;
  const contentType = file.type || 'video/mp4';

  try {
    setStatus('Requesting upload link...');
    const uRes = await fetch('/api/upload-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: file.name, content_type: contentType, passcode })
    });
    if (!uRes.ok) throw new Error((await uRes.json()).detail || 'Failed to get upload URL');
    const { job_id, upload_url } = await uRes.json();

    setStatus('Uploading video to Cloud Storage (0%)...');
    await putFile(upload_url, file, contentType, (pct) => {
      barFill.style.width = Math.round(pct * 0.45) + '%';
      setStatus(`Uploading video (${pct}%)...`);
    });

    barFill.style.width = '50%';
    setStatus('Running roboUmpire 3D tracking & DRS pipeline...');

    const pRes = await fetch(`/api/jobs/${job_id}/process`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        batter: document.getElementById('batter').value,
        distance_ft: parseFloat(document.getElementById('dist').value) || 23,
        stump_in: parseFloat(document.getElementById('stump').value) || 31,
        passcode
      })
    });
    if (!pRes.ok) throw new Error((await pRes.json()).detail || 'Processing failed');

    const reader = pRes.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    let viewerUrl = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.log) appendLog(ev.log);
        if (ev.progress) barFill.style.width = ev.progress + '%';
        if (ev.error) throw new Error(ev.error);
        if (ev.viewer_url) viewerUrl = ev.viewer_url;
      }
    }

    if (viewerUrl) {
      barFill.style.width = '100%';
      setStatus('Done! Opening DRS Replay Viewer...');
      window.location.href = viewerUrl;
    } else {
      throw new Error('Pipeline finished without generating a viewer.');
    }
  } catch (err) {
    setStatus('Error: ' + err.message, true);
    goBtn.disabled = false;
  }
};

loadSessions();
</script>
</body>
</html>
"""


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index():
    pass_html = (
        '<label for="passcode">Passcode</label>'
        '<input type="password" id="passcode" placeholder="Enter passcode" />'
        if PASSCODE
        else ""
    )
    return INDEX_HTML.replace("__PASSCODE_FIELD__", pass_html)


@app.post("/api/upload-url")
def create_upload_url(req: UploadUrlRequest):
    _check_passcode(req.passcode)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    job_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
    if _is_local():
        _local_job_dir(job_id)
        return {"job_id": job_id, "upload_url": f"/api/local-upload/{job_id}", "content_type": req.content_type}
    bucket = _get_bucket()
    blob = bucket.blob(f"jobs/{job_id}/input.mp4")
    url = _signed_url(blob, method="PUT", content_type=req.content_type, minutes=30)
    return {"job_id": job_id, "upload_url": url, "content_type": req.content_type}


@app.put("/api/local-upload/{job_id}")
async def local_upload(job_id: str, request: Request):
    if not _is_local():
        raise HTTPException(status_code=404, detail="Not available in cloud mode.")
    _validate_job_id(job_id)
    dest = _local_job_dir(job_id) / "input.mp4"
    with dest.open("wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/process")
def process_job(job_id: str, req: ProcessRequest):
    _check_passcode(req.passcode)
    _validate_job_id(job_id)
    local_mode = _is_local()
    bucket = None if local_mode else _get_bucket()

    def stream():
        workdir = None if local_mode else Path(tempfile.mkdtemp(prefix=f"roboumpire_{job_id}_"))
        try:
            if local_mode:
                out_dir = _local_job_dir(job_id)
                in_video = out_dir / "input.mp4"
                if not in_video.exists():
                    yield json.dumps({"error": "Uploaded video not found locally."}) + "\n"
                    return
                yield json.dumps({"log": "Starting local pipeline...", "progress": 55}) + "\n"
            else:
                assert workdir is not None and bucket is not None
                in_video = workdir / "input.mp4"
                out_dir = workdir / "output"
                out_dir.mkdir()

                yield json.dumps({"log": "Downloading uploaded video...", "progress": 55}) + "\n"
                in_blob = bucket.blob(f"jobs/{job_id}/input.mp4")
                if not in_blob.exists():
                    yield json.dumps({"error": "Uploaded video not found in Cloud Storage."}) + "\n"
                    return
                in_blob.download_to_filename(str(in_video))

            cmd = [
                sys.executable,
                str(Path(__file__).parent / "run_pipeline.py"),
                str(in_video),
                "--out",
                str(out_dir),
                "--distance-ft",
                str(req.distance_ft),
                "--stump-in",
                str(req.stump_in),
                "--batter",
                req.batter,
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            progress = 60
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if "[2/3]" in line:
                    progress = 72
                elif "[3/3]" in line:
                    progress = 85
                yield json.dumps({"log": line, "progress": progress}) + "\n"

            rc = proc.wait()
            if rc != 0:
                yield json.dumps({"error": f"Pipeline exited with code {rc}."}) + "\n"
                return

            trajs_file = out_dir / "trajectories.json"
            n_deliv = len(json.loads(trajs_file.read_text())) if trajs_file.exists() else 0
            meta = {
                "job_id": job_id,
                "deliveries": n_deliv,
                "batter": req.batter,
                "distance_ft": req.distance_ft,
                "stump_in": req.stump_in,
            }

            if local_mode:
                (out_dir / "meta.json").write_text(json.dumps(meta))
            else:
                assert bucket is not None
                yield json.dumps({"log": "Uploading DRS replays to Cloud Storage...", "progress": 93}) + "\n"
                upload_exts = {".mp4", ".png", ".html", ".json", ".jpg"}
                for f in sorted(out_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in upload_exts:
                        b = bucket.blob(f"jobs/{job_id}/{f.name}")
                        b.upload_from_filename(str(f))

                meta_blob = bucket.blob(f"jobs/{job_id}/meta.json")
                meta_blob.upload_from_string(json.dumps(meta), content_type="application/json")

            yield json.dumps({"progress": 100, "viewer_url": f"/jobs/{job_id}/viewer.html"}) + "\n"
        except Exception as exc:
            yield json.dumps({"error": str(exc)}) + "\n"
        finally:
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/api/sessions")
def list_sessions():
    sessions = []
    if _is_local():
        if LOCAL_DATA_DIR.exists():
            for meta_file in LOCAL_DATA_DIR.glob("*/meta.json"):
                try:
                    sessions.append(json.loads(meta_file.read_text()))
                except Exception:
                    pass
    else:
        bucket = _get_bucket()
        for blob in bucket.list_blobs(prefix="jobs/"):
            if blob.name.endswith("/meta.json"):
                try:
                    sessions.append(json.loads(blob.download_as_text()))
                except Exception:
                    pass
    sessions.sort(key=lambda s: s.get("job_id", ""), reverse=True)
    return {"sessions": sessions[:20]}


@app.get("/jobs/{job_id}/viewer.html", response_class=HTMLResponse)
def get_viewer(job_id: str):
    _validate_job_id(job_id)
    if _is_local():
        vfile = LOCAL_DATA_DIR / job_id / "viewer.html"
        if not vfile.exists():
            raise HTTPException(status_code=404, detail="Viewer not found.")
        html = vfile.read_text()
    else:
        bucket = _get_bucket()
        blob = bucket.blob(f"jobs/{job_id}/viewer.html")
        if not blob.exists():
            raise HTTPException(status_code=404, detail="Viewer not found.")
        html = blob.download_as_text()
    back_link = (
        '<div style="margin-bottom:12px;">'
        '<a href="/" style="color:#8db4ff;text-decoration:none;font-size:14px;font-weight:600;">'
        "&larr; Upload another video</a></div>"
    )
    html = html.replace("<h1>", back_link + "<h1>", 1)
    return HTMLResponse(html)


@app.get("/jobs/{job_id}/{filename}")
def get_job_asset(job_id: str, filename: str):
    _validate_job_id(job_id)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if _is_local():
        fpath = LOCAL_DATA_DIR / job_id / filename
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(fpath)
    bucket = _get_bucket()
    blob = bucket.blob(f"jobs/{job_id}/{filename}")
    if not blob.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return RedirectResponse(_signed_url(blob, method="GET", minutes=60), status_code=302)
