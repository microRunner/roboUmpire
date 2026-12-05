"""Generate a clean local HTML viewer with external controls (no overlay over the video)."""

import json
import sys
from pathlib import Path


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>roboUmpire — DRS Replay Viewer</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #101218; color: #eef1f7; font-family: system-ui, -apple-system, sans-serif; padding: 16px; }
  h1 { margin: 0 0 12px; font-size: 20px; display: flex; align-items: center; gap: 10px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .tab { background: #1e2230; color: #cfd6e6; border: 1px solid #32384c; border-radius: 8px; padding: 8px 14px; cursor: pointer; font-weight: 600; font-size: 14px; }
  .tab.active { background: #2c6bed; color: #fff; border-color: #4f86f7; }
  .tab .badge { margin-left: 6px; padding: 2px 6px; border-radius: 4px; font-size: 11px; }
  .b-out { background: #d62828; color: #fff; }
  .b-not { background: #2b9348; color: #fff; }
  .b-ump { background: #e09f00; color: #111; }
  .grid { display: flex; flex-wrap: wrap; gap: 20px; align-items: flex-start; }
  .video-col { width: 420px; max-width: 100%; }
  video { width: 100%; display: block; border-radius: 10px; background: #000; border: 1px solid #2b3042; }
  .controls { margin-top: 10px; background: #1a1e2a; border: 1px solid #2b3042; border-radius: 10px; padding: 10px; }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }
  button.ctrl { background: #2a3044; color: #fff; border: none; border-radius: 6px; padding: 7px 12px; cursor: pointer; font-weight: 600; font-size: 13px; }
  button.ctrl:hover { background: #3b4460; }
  input[type=range] { width: 100%; accent-color: #4f86f7; }
  .time { font-size: 12px; color: #9aa5be; margin-left: auto; font-variant-numeric: tabular-nums; }
  .summary-col { flex: 1; min-width: 320px; }
  .summary-col img { width: 100%; max-width: 780px; border-radius: 10px; border: 1px solid #2b3042; display: block; }
</style>
</head>
<body>
  <h1>roboUmpire — DRS Replay Viewer</h1>
  <div class="tabs" id="tabs"></div>
  <div class="grid">
    <div class="video-col">
      <video id="vid" playsinline preload="auto"></video>
      <div class="controls">
        <div class="btn-row">
          <button class="ctrl" id="playBtn">Play / Pause</button>
          <button class="ctrl" id="prevBtn">-1 Frame</button>
          <button class="ctrl" id="nextBtn">+1 Frame</button>
          <button class="ctrl" id="restartBtn">Restart</button>
          <span class="time" id="timeLbl">0.00s / 0.00s</span>
        </div>
        <input type="range" id="scrub" min="0" max="1000" value="0" />
      </div>
    </div>
    <div class="summary-col">
      <img id="sumImg" alt="Delivery diagnostic summary" />
    </div>
  </div>
<script>
const DELIVERIES = __DATA__;
const vid = document.getElementById('vid');
const sumImg = document.getElementById('sumImg');
const tabs = document.getElementById('tabs');
const scrub = document.getElementById('scrub');
const timeLbl = document.getElementById('timeLbl');
const playBtn = document.getElementById('playBtn');

function selectDelivery(idx) {
  const d = DELIVERIES[idx];
  document.querySelectorAll('.tab').forEach((el, i) => el.classList.toggle('active', i === idx));
  vid.src = d.mp4;
  sumImg.src = d.png;
  vid.load();
  vid.play().catch(() => {});
}

DELIVERIES.forEach((d, idx) => {
  const btn = document.createElement('button');
  btn.className = 'tab';
  const cls = d.decision === 'OUT' ? 'b-out' : (d.decision === "UMPIRE'S CALL" ? 'b-ump' : 'b-not');
  btn.innerHTML = `#${d.id} (${d.speed.toFixed(1)} km/h)<span class="badge ${cls}">${d.decision}</span>`;
  btn.onclick = () => selectDelivery(idx);
  tabs.appendChild(btn);
});

playBtn.onclick = () => vid.paused ? vid.play() : vid.pause();
document.getElementById('restartBtn').onclick = () => { vid.currentTime = 0; vid.play(); };
document.getElementById('prevBtn').onclick = () => { vid.pause(); vid.currentTime = Math.max(0, vid.currentTime - 1/15); };
document.getElementById('nextBtn').onclick = () => { vid.pause(); vid.currentTime = Math.min(vid.duration || 0, vid.currentTime + 1/15); };
scrub.oninput = () => { if (vid.duration) vid.currentTime = (scrub.value / 1000) * vid.duration; };
vid.ontimeupdate = () => {
  if (vid.duration) {
    scrub.value = Math.round((vid.currentTime / vid.duration) * 1000);
    timeLbl.textContent = `${vid.currentTime.toFixed(2)}s / ${vid.duration.toFixed(2)}s`;
  }
};
window.onkeydown = (e) => {
  if (e.code === 'Space') { e.preventDefault(); playBtn.click(); }
  if (e.code === 'ArrowLeft') { e.preventDefault(); document.getElementById('prevBtn').click(); }
  if (e.code === 'ArrowRight') { e.preventDefault(); document.getElementById('nextBtn').click(); }
};
if (DELIVERIES.length > 0) selectDelivery(0);
</script>
</body>
</html>
"""


def build_viewer(out_dir: str) -> str:
    p = Path(out_dir)
    trajs = json.loads((p / "trajectories.json").read_text())
    items = []
    for t in trajs:
        did = t["delivery_id"]
        dec = t["lbw"]["decision"] if t.get("lbw") else t["verdict"]
        items.append({
            "id": did,
            "decision": dec,
            "speed": t["speed_kmh"],
            "mp4": f"delivery_{did:02d}_hawkeye.mp4",
            "png": f"delivery_{did:02d}_summary.png",
        })
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(items))
    out_file = p / "viewer.html"
    out_file.write_text(html)
    return str(out_file)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "output"
    print("Wrote", build_viewer(target))
