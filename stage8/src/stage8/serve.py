"""FastAPI server exposing the instrumented refiner analysis over HTTP + SSE.

Endpoints:
  GET  /api/model              -> model metadata (shapes, params, config)
  POST /api/analyze            -> upload an image + settings, returns a job id
  GET  /api/analyze/{id}/sse   -> SSE stream of the analysis results
  GET  /api/serial/{id}        -> serial (blocking) JSON for one-shot use
  GET  /                    -> static web UI

Run:
    uv run stage8-analysis-serve
    # or: uv run python -m stage8.serve
"""

from __future__ import annotations

import base64
import io
import json
import os
import queue
import threading
import uuid

import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from PIL import Image

from stage8.refiner import Diffusion
from stage8.refiner_train import (
    BETA_END,
    BETA_START,
    DOWNSCALE,
    EMBED_DIM,
    MLP_RATIO,
    MODEL_FILE,
    N_HEADS,
    N_LAYERS,
    TARGET_SIZE,
    TIMESTEPS,
    TOKEN_PATCH,
    make_coarse,
)
from stage8.refiner_data import crop_square, to_tensor
from stage8.analyze import (
    InstrumentedDiT,
    attention_diagnostics,
    attention_maps,
    lap_error,
    layer_contribution,
    psnr,
    quality_curves,
    run_analysis,
    ssim,
    timestep_spectrum,
    token_feature_maps,
    weight_stats,
)

app = FastAPI(title="Refiner Model Explorer")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL: InstrumentedDiT | None = None
_DIFFUSION: Diffusion | None = None

# job bookkeeping: each job has a thread-safe queue of events + a result slot
JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def get_model() -> InstrumentedDiT:
    global _MODEL
    if _MODEL is None:
        _MODEL = InstrumentedDiT(
            img_size=TARGET_SIZE,
            patch_size=TOKEN_PATCH,
            in_ch=3,
            cond_ch=3,
            embed_dim=EMBED_DIM,
            n_heads=N_HEADS,
            n_layers=N_LAYERS,
            mlp_ratio=MLP_RATIO,
        ).to(DEVICE)
        if os.path.exists(MODEL_FILE):
            ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
            try:
                _MODEL.load_state_dict(ckpt["model"])
                print(f"loaded {MODEL_FILE} at step {ckpt.get('step')}")
            except RuntimeError as e:
                print("checkpoint mismatch - fresh weights", e)
        _MODEL.eval()
    return _MODEL


def get_diffusion() -> Diffusion:
    global _DIFFUSION
    if _DIFFUSION is None:
        _DIFFUSION = Diffusion(TIMESTEPS, BETA_START, BETA_END)
    return _DIFFUSION


# --------------------------------------------------------------------------- #
# Helpers: image <-> JSON
# --------------------------------------------------------------------------- #
def _to_01(t: Tensor) -> np.ndarray:
    """Convert a (C,H,W) or (B,C,H,W) tensor in [-1,1] to (H,W,C) [0,1] numpy.

    For a batched tensor the first batch element is used.
    """
    x = (t.clamp(-1, 1) + 1) / 2
    x = x.detach().cpu().float()
    if x.dim() == 4:
        x = x[0]  # (C,H,W)
    if x.dim() == 3:
        x = x.permute(1, 2, 0)  # (H,W,C)
    return x.numpy()


def _b64_png(img: np.ndarray, max_side: int = 512) -> str:
    """Downscale if needed, then PNG-encode to a data-URL string."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        pil = Image.fromarray((img * 255).astype(np.uint8)).resize((nw, nh), Image.BICUBIC)
    else:
        pil = Image.fromarray((img * 255).astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def _push(job: dict, event: str, data: dict | None = None):
    job["queue"].put({"event": event, "data": data or {}})


def _run_job(job_id: str, image_arr: np.ndarray, target_arr: np.ndarray | None,
             strength: float, steps: int, eta: float, seed: int,
             guidance_scale: float):
    """Background thread: run analysis, stream events."""
    job = JOBS[job_id]
    try:
        model = get_model()
        diffusion = get_diffusion()

        _push(job, "status", {"msg": "preprocessing"})
        img = Image.fromarray(image_arr)
        img = crop_square(img).resize((TARGET_SIZE, TARGET_SIZE), Image.BICUBIC)
        target = to_tensor(img).to(DEVICE)
        coarse = make_coarse(target.unsqueeze(0), DOWNSCALE)

        if target_arr is not None:
            gt = to_tensor(
                crop_square(Image.fromarray(target_arr)).resize(
                    (TARGET_SIZE, TARGET_SIZE), Image.BICUBIC
                )
            ).to(DEVICE)
        else:
            gt = None

        # emit coarse + target previews
        _push(job, "images", {
            "coarse": _b64_png(_to_01(coarse[0])),
            "target": _b64_png(_to_01(target)) if gt is None else _b64_png(_to_01(gt)),
        })

        _push(job, "status", {"msg": "denoising"})
        with torch.no_grad():
            result = run_analysis(
                model, diffusion, coarse, target=gt, strength=strength,
                sampling_steps=steps, eta=eta, seed=seed,
                guidance_scale=guidance_scale, record_final_forward=True,
            )

        # emit the trajectory (downsampled if huge)
        traj = []
        for r in result.steps:
            traj.append({
                "step": r.step,
                "timestep": r.timestep,
                "x0": _b64_png(_to_01(r.x0_pred), max_side=256),
                "image": _b64_png(_to_01(r.image), max_side=256),
            })
        _push(job, "trajectory", {"steps": traj})

        _push(job, "status", {"msg": "computing analysis"})

        final = _to_01(result.final[0])
        _push(job, "final", {
            "image": _b64_png(final),
            "psnr": psnr(result.final[0], gt) if gt is not None else None,
            "ssim": ssim(result.final[0], gt) if gt is not None else None,
        })

        # interpretability
        _push(job, "attn", {"layers": attention_maps(model)})
        _push(job, "attn_diag", attention_diagnostics(model))
        _push(job, "tokens", {"layers": token_feature_maps(model)})
        _push(job, "timestep", timestep_spectrum(model, diffusion))
        _push(job, "weights", weight_stats(model))
        _push(job, "layers", layer_contribution(model))

        if gt is not None:
            _push(job, "quality", quality_curves(result, gt))

        _push(job, "done", {"ok": True})
    except Exception as e:  # pragma: no cover
        import traceback

        traceback.print_exc()
        _push(job, "done", {"ok": False, "error": str(e)})


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/api/model")
def api_model():
    model = get_model()
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "device": DEVICE,
        "img_size": TARGET_SIZE,
        "patch_size": TOKEN_PATCH,
        "grid": model.grid,
        "n_patches": model.n_patches,
        "embed_dim": EMBED_DIM,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
        "mlp_ratio": MLP_RATIO,
        "downscale": DOWNSCALE,
        "timesteps": TIMESTEPS,
        "params": n_params,
        "checkpoint": os.path.basename(MODEL_FILE),
    }


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    target: UploadFile | None = File(None),
    strength: float = Form(1.0),
    steps: int = Form(20),
    eta: float = Form(0.0),
    seed: int = Form(0),
    guidance: float = Form(1.0),
):
    data = await file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    image_arr = np.asarray(img)

    target_arr = None
    if target is not None:
        tdata = await target.read()
        target_arr = np.asarray(Image.open(io.BytesIO(tdata)).convert("RGB"))

    job_id = uuid.uuid4().hex[:12]
    job = {"queue": queue.Queue(), "done": threading.Event(), "result": None}
    with _JOBS_LOCK:
        JOBS[job_id] = job

    threading.Thread(
        target=_run_job,
        args=(job_id, image_arr, target_arr, strength, steps, eta, seed, guidance),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.get("/api/analyze/{job_id}/sse")
def api_sse(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "unknown job"}, status_code=404)

    async def gen():
        yield "retry: 1000\n\n"
        while True:
            try:
                item = job["queue"].get(timeout=0.1)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            evt = item["event"]
            data = json.dumps(item["data"])
            yield f"event: {evt}\ndata: {data}\n\n"
            if evt == "done":
                break
        with _JOBS_LOCK:
            JOBS.pop(job_id, None)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/analyze/{job_id}/serial")
def api_serial(job_id: str):
    """Block until the job completes, then return everything as one JSON blob."""
    job = JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "unknown job"}, status_code=404)
    job["done"].wait(timeout=600)
    return JSONResponse({"ok": True})


@app.get("/")
def index():
    return HTMLResponse(INDEX_HTML)


INDEX_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Refiner Model Explorer</title>
<style>
:root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --fg:#e6edf3; --dim:#8b949e; --acc:#58a6ff; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); }
header { padding:14px 20px; border-bottom:1px solid var(--border); display:flex; align-items:center; gap:14px; }
header h1 { font-size:15px; margin:0; font-weight:600; }
#modelInfo { font-size:12px; color:var(--dim); margin-left:auto; text-align:right; }
main { display:grid; grid-template-columns: 320px 1fr; gap:16px; padding:16px; }
.panel { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; }
h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--dim); margin:0 0 12px; }
label { display:block; font-size:12px; color:var(--dim); margin:10px 0 4px; }
input[type=number], select { width:100%; padding:6px 8px; background:#0d1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; font-size:13px; }
input[type=range] { width:100%; }
button { width:100%; margin-top:16px; padding:10px; background:var(--acc); color:#fff; border:none; border-radius:6px; font-weight:600; cursor:pointer; font-size:14px; }
button:disabled { opacity:.5; cursor:not-allowed; }
#status { font-size:12px; color:var(--dim); margin-top:12px; min-height:16px; }
.section { margin-bottom:22px; }
.imggrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(140px,1fr)); gap:8px; }
.imggrid img { width:100%; border-radius:6px; border:1px solid var(--border); }
.imggrid .cap { font-size:11px; color:var(--dim); text-align:center; }
.heatgrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(80px,1fr)); gap:6px; }
.heatgrid img { width:100%; border-radius:4px; border:1px solid var(--border); }
.heatgrid .cap { font-size:10px; color:var(--dim); text-align:center; }
#tabs .tab { padding:8px 12px; background:transparent; color:var(--dim); border:1px solid var(--border); cursor:pointer; border-radius:6px; margin-right:6px; font-size:12px; }
#tabs .tab.active { background:var(--acc); color:#fff; border-color:var(--acc); }
.tabpane { display:none; }
.tabpane.active { display:block; }
table { width:100%; border-collapse:collapse; font-size:11px; }
th,td { text-align:left; padding:4px 6px; border-bottom:1px solid var(--border); }
th { color:var(--dim); }
canvas { width:100%; border-radius:6px; }
a { color:var(--acc); }
</style></head><body>
<header>
  <h1>Refiner Model Explorer — image-to-image diffusion DiT</h1>
  <div id="modelInfo">loading model info…</div>
</header>
<main>
  <aside class="panel">
    <h2>Run analysis</h2>
    <label>Input image</label>
    <input type="file" id="file" accept="image/*">
    <label>Ground-truth target (optional, for metrics)</label>
    <input type="file" id="targetFile" accept="image/*">
    <label>Strength (<span id="strengthVal">1.0</span>)</label>
    <input type="range" id="strength" min="0.05" max="1.0" step="0.05" value="1.0">
    <label>CFG guidance (<span id="guidanceVal">2.5</span>)</label>
    <input type="range" id="guidance" min="1.0" max="5.0" step="0.1" value="2.5">
    <label>Sampling steps (<span id="stepsVal">20</span>)</label>
    <input type="range" id="steps" min="3" max="100" step="1" value="20">
    <label>Eta (DDIM→DDPM) (<span id="etaVal">0.0</span>)</label>
    <input type="range" id="eta" min="0" max="1" step="0.1" value="0">
    <label>Seed</label>
    <input type="number" id="seed" value="0">
    <button id="runBtn">Analyze</button>
    <div id="status">idle</div>
  </aside>
  <section class="panel">
    <div id="tabs">
      <button class="tab active" data-pane="overview">Overview</button>
      <button class="tab" data-pane="trajectory">Denoising trajectory</button>
      <button class="tab" data-pane="attention">Attention maps</button>
      <button class="tab" data-pane="attndiag">Head diagnostics</button>
      <button class="tab" data-pane="tokens">Token activations</button>
      <button class="tab" data-pane="graphs">Graphs</button>
      <button class="tab" data-pane="weights">Weights</button>
    </div>
    <div id="overview" class="tabpane active"></div>
    <div id="trajectory" class="tabpane"></div>
    <div id="attention" class="tabpane"></div>
    <div id="attndiag" class="tabpane"></div>
    <div id="tokens" class="tabpane"></div>
    <div id="graphs" class="tabpane"></div>
    <div id="weights" class="tabpane"></div>
  </section>
</main>
<script>
const $ = s => document.querySelector(s);
const state = { modelId:null };

fetch('/api/model').then(r=>r.json()).then(m=>{
  state.m = m;
  $('#modelInfo').innerHTML = `step? device <b>${m.device}</b> · ${m.img_size}×${m.img_size} · patch ${m.patch_size} → ${m.n_patches} tokens<br>`+
    `DiT ${m.n_layers} layers · ${m.n_heads} heads · embed ${m.embed_dim} · <b>${(m.params/1e6).toFixed(1)}M</b> params<br>checkpoint: ${m.checkpoint}`;
});

// sliders
[['strength','strengthVal'],['guidance','guidanceVal'],['steps','stepsVal'],['eta','etaVal']].forEach(([id,out])=>{
  $('#'+id).addEventListener('input',e=>{ $('#'+out).textContent=e.target.value; });
});
$('#eta').addEventListener('input',e=>{ $('#etaVal').textContent=(+e.target.value).toFixed(1); });
$('#guidance').addEventListener('input',e=>{ $('#guidanceVal').textContent=(+e.target.value).toFixed(1); });

// tabs
document.querySelectorAll('.tab').forEach(t=>{
  t.addEventListener('click',()=>{
    document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
    document.querySelectorAll('.tabpane').forEach(x=>x.classList.remove('active'));
    t.classList.add('active');
    $('#'+t.dataset.pane).classList.add('active');
  });
});

function img(b64){ return `<img src="${b64}">`; }
function grid(arr, caption){ return `<div class="imggrid">${arr.map((v,i)=>`<div><img src="${v}"><div class="cap">${caption(i)}</div></div>`).join('')}</div>`; }

function mkCanvas(parent, h=200){
  const c = document.createElement('canvas'); c.height=h;
  parent.appendChild(c); return c;
}
function drawLine(c, xs, ys, color='#58a6ff', label){
  const ctx=c.getContext('2d'); const W=c.width=c.clientWidth||800, H=c.height;
  const pad=28;
  const minY=Math.min(...ys), maxY=Math.max(...ys), rng=(maxY-minY)||1;
  const minX=Math.min(...xs), maxX=Math.max(...xs), rngX=(maxX-minX)||1;
  ctx.strokeStyle=color; ctx.lineWidth=1.5; ctx.beginPath();
  ys.forEach((y,i)=>{ const px=pad+(xs[i]-minX)/rngX*(W-2*pad); const py=H-pad-(y-minY)/rng*(H-2*pad);
    i?ctx.lineTo(px,py):ctx.moveTo(px,py); });
  ctx.stroke();
  ctx.fillStyle='#8b949e'; ctx.font='10px sans-serif';
  ctx.fillText(label, pad, 12);
  ctx.fillText(maxY.toFixed(3), pad, pad-6); ctx.fillText(minY.toFixed(3), pad, H-6);
  // axes
  ctx.strokeStyle='#30363d'; ctx.strokeRect(pad,pad,W-2*pad,H-2*pad);
}
function drawBars(c, labels, vals, color){
  const ctx=c.getContext('2d'); const W=c.width=c.clientWidth||800, H=c.height;
  const pad=28; const n=labels.length; const bw=(W-2*pad)/n;
  const max=Math.max(...vals)||1;
  labels.forEach((l,i)=>{ const h=(vals[i]/max)*(H-2*pad); ctx.fillStyle=color; ctx.fillRect(pad+i*bw, H-pad-h, bw*.7, h); });
  ctx.strokeStyle='#30363d'; ctx.strokeRect(pad,pad,W-2*pad,H-2*pad);
}
function drawHist(c, values, nbins=40){
  const ctx=c.getContext('2d'); const W=c.width=c.clientWidth||800, H=c.height;
  const pad=28; const min=Math.min(...values), max=Math.max(...values), rng=(max-min)||1;
  const bins=new Array(nbins).fill(0);
  values.forEach(v=>{ let i=Math.floor((v-min)/rng*nbins); if(i>=nbins)i=nbins-1; bins[i]++; });
  const bmax=Math.max(...bins)||1; const bw=(W-2*pad)/nbins;
  bins.forEach((b,i)=>{ const h=b/bmax*(H-2*pad); ctx.fillStyle='#58a6ff'; ctx.fillRect(pad+i*bw,H-pad-h,bw*.9,h); });
  ctx.strokeStyle='#30363d'; ctx.strokeRect(pad,pad,W-2*pad,H-2*pad);
  ctx.fillStyle='#8b949e'; ctx.font='10px sans-serif'; ctx.fillText(`min ${min.toFixed(3)}`,pad,12); ctx.fillText(`max ${max.toFixed(3)}`,pad+H*0.4,12);
}

// ---- SSE handling ----
function runAnalysis(){
  const f = $('#file').files[0]; if(!f){ alert('choose an image'); return; }
  const fd = new FormData(); fd.append('file', f);
  if($('#targetFile').files[0]) fd.append('target', $('#targetFile').files[0]);
  fd.append('strength', $('#strength').value);
  fd.append('guidance', $('#guidance').value);
  fd.append('steps', $('#steps').value);
  fd.append('eta', $('#eta').value);
  fd.append('seed', $('#seed').value);
  const btn=$('#runBtn'); btn.disabled=true; btn.textContent='Analyzing…';
  $('#status').textContent='uploading…';
  // clear panes
  ['overview','trajectory','attention','attndiag','tokens','graphs','weights'].forEach(p=>$('#'+p).innerHTML='');

  fetch('/api/analyze',{method:'POST',body:fd}).then(r=>r.json()).then(({job_id})=>{
    const es = new EventSource(`/api/analyze/${job_id}/sse`);
    es.addEventListener('status', e=>{ const d=JSON.parse(e.data); $('#status').textContent=d.msg; });
    es.addEventListener('images', e=>{
      const d=JSON.parse(e.data);
      $('#overview').innerHTML = `<div class="section"><h2>Input & target</h2>
        <div class="imggrid">
          <div><img src="${d.coarse}"><div class="cap">coarse (${state.m.downscale}× down)</div></div>
          ${d.target?`<div><img src="${d.target}"><div class="cap">target</div></div>`:''}
        </div></div>`;
    });
    es.addEventListener('trajectory', e=>{
      const d=JSON.parse(e.data);
      const steps = d.steps;
      $('#trajectory').innerHTML = `<div class="section"><h2>Denoising trajectory (${steps.length} steps)</h2>
        <input type="range" id="trajSlider" min="0" max="${steps.length-1}" value="${steps.length-1}">
        <div style="display:flex;gap:10px;margin-top:8px">
          <div style="flex:1"><img id="trajX0" style="width:100%"><div class="cap">predicted x0</div></div>
          <div style="flex:1"><img id="trajImg" style="width:100%"><div class="cap">current x_t</div></div>
        </div></div>`;
      window._traj = d.steps;
      const show = i=>{ const s=d.steps[i]; $('#trajX0').src=s.x0; $('#trajImg').src=s.image;
        $('#trajX0').parentElement.querySelector('.cap').textContent = `x0 @ step ${s.step} (t=${s.timestep})`;
        $('#trajImg').parentElement.querySelector('.cap').textContent = `x_t @ step ${s.step}`; };
      $('#trajSlider').addEventListener('input',e=>show(+e.target.value));
      show(d.steps.length-1);
    });
    es.addEventListener('final', e=>{
      const d=JSON.parse(e.data);
      $('#overview').insertAdjacentHTML('beforeend',
        `<div class="section"><h2>Result</h2><img src="${d.image}" style="max-width:400px;border-radius:8px">
        ${d.psnr!=null?`<div style="font-size:12px;color:var(--dim);margin-top:6px">PSNR ${d.psnr.toFixed(2)} dB · SSIM ${d.ssim.toFixed(3)}</div>`:''}</div>`);
    });
    es.addEventListener('attn', e=>{
      const d=JSON.parse(e.data);
      const layers = Object.entries(d.layers);
      let html='<div class="section"><h2>Attention (mean received per token, per layer)</h2><div class="heatgrid">';
      layers.forEach(([name,l])=>{ html += `<div><img src="${b64FromArr(l.mean)}"><div class="cap">${name}</div></div>`; });
      html+='</div></div>';
      // per-head for first + last layer
      const fl=layers[0], ll=layers[layers.length-1];
      html+='<div class="section"><h2>Per-head attention — first layer</h2><div class="heatgrid">';
      fl[1].heads.forEach((h,i)=>{ html+=`<div><img src="${b64FromArr(h)}"><div class="cap">h${i}</div></div>`; });
      html+='</div></div>';
      html+='<div class="section"><h2>Per-head attention — last layer</h2><div class="heatgrid">';
      ll[1].heads.forEach((h,i)=>{ html+=`<div><img src="${b64FromArr(h)}"><div class="cap">h${i}</div></div>`; });
      html+='</div></div>';
      $('#attention').innerHTML = html;
    });
    es.addEventListener('attn_diag', e=>{
      const d=JSON.parse(e.data);
      let html='';
      Object.entries(d).forEach(([lidx, L])=>{
        html += '<div class="section"><h2>Layer '+lidx+' — per-head entropy &amp; logit stats</h2>';
        html += '<div style="font-size:11px;color:var(--dim);margin-bottom:6px">shared map scale p2–p98 = ['+L.vmin.toExponential(2)+', '+L.vmax.toExponential(2)+'] · entropy max log('+L.n_tokens+') = '+L.entropy_max.toFixed(2)+' nats</div>';
        const cEnt = mkCanvas($('#attndiag'), 160);
        drawBars(cEnt, L.heads.map(h=>'h'+h.head), L.heads.map(h=>h.entropy), '#3fb950');
        html += '<div class="heatgrid">';
        L.heads.forEach(h=>{
          html += '<div><img src="'+sharedScaleB64(h.map, L.vmin, L.vmax)+'"><div class="cap">h'+h.head+'<br>H='+h.entropy.toFixed(2)+'</div></div>';
        });
        html += '</div>';
        html += '<table><tr><th>head</th><th>entropy (nats)</th><th>norm (1=uniform)</th><th>logit mean</th><th>max-logit mean</th></tr>';
        L.heads.forEach(h=>{
          html += '<tr><td>h'+h.head+'</td><td>'+h.entropy.toFixed(2)+'</td><td>'+h.entropy_norm.toFixed(3)+'</td><td>'+((h.logit_mean??0).toFixed(2))+'</td><td>'+((h.logit_max_mean??0).toFixed(2))+'</td></tr>';
        });
        html += '</table></div>';
      });
      $('#attndiag').innerHTML = html;
    });
    es.addEventListener('tokens', e=>{
      const d=JSON.parse(e.data);
      let html='<div class="section"><h2>Token feature maps (PCA→RGB, per layer)</h2><div class="heatgrid">';
      Object.entries(d.layers).forEach(([name,rgb])=>{ html+=`<div><img src="${rgbToB64(rgb)}"><div class="cap">${name}</div></div>`; });
      html+='</div></div>';
      $('#tokens').innerHTML=html;
    });
    es.addEventListener('timestep', e=>{
      const d=JSON.parse(e.data);
      const g=$('#graphs');
      if(d.alpha_bar){
        const c=mkCanvas(g); drawLine(c, d.alpha_bar.map((_,i)=>i), d.alpha_bar, '#58a6ff', 'ᾱ (cosine schedule)');
        const c2=mkCanvas(g); drawLine(c2, d.sigma.map((_,i)=>i), d.sigma, '#f78166', 'σ = sqrt(1-ᾱ)');
      }
      if(d.t_embed) { const c3=mkCanvas(g); drawLine(c3, d.t_embed.map((_,i)=>i), d.t_embed, '#3fb950', 't-embed (first 256 dims)'); }
    });
    es.addEventListener('weights', e=>{
      const d=JSON.parse(e.data);
      const absmeans = d.params.map(p=>p.abs_mean);
      const c=mkCanvas($('#weights'),220); drawBars(c, d.params.map(p=>p.name.split('.').slice(-2).join('.')), absmeans, '#58a6ff');
    });
    es.addEventListener('layers', e=>{
      const d=JSON.parse(e.data);
      const c=mkCanvas($('#graphs')); drawLine(c, d.layer_names.map((_,i)=>i), d.feature_norms, '#d2a8ff','feature norm per layer');
      const c2=mkCanvas($('#graphs')); drawLine(c2, d.layer_names.map((_,i)=>i), d.norm_deltas, '#f78166','residual contribution');
    });
    es.addEventListener('quality', e=>{
      const d=JSON.parse(e.data);
      const c=mkCanvas($('#graphs')); drawLine(c, d.step, d.psnr_x0, '#58a6ff','PSNR vs target (per step)');
      const c2=mkCanvas($('#graphs')); drawLine(c2, d.step, d.ssim_x0, '#3fb950','SSIM vs target (per step)');
      const c3=mkCanvas($('#graphs')); drawLine(c3, d.step, d.lap_x0, '#f78166','Laplacian error vs target');
    });
    es.addEventListener('done', e=>{
      const d=JSON.parse(e.data);
      $('#status').textContent = d.ok ? 'done' : ('error: '+d.error);
      $('#runBtn').disabled=false; $('#runBtn').textContent='Analyze';
      es.close();
    });
  });
}
$('#runBtn').addEventListener('click', runAnalysis);

// helpers to turn numeric arrays into images (for attn/token maps)
function arrToCanvas2D(arr){
  const h=arr.length, w=arr[0].length;
  const c=document.createElement('canvas'); c.width=w; c.height=h;
  const ctx=c.getContext('2d'); const id=ctx.createImageData(w,h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){ const v=arr[y][x]*255; const i=(y*w+x)*4;
    id.data[i]=v; id.data[i+1]=v; id.data[i+2]=v; id.data[i+3]=255; }
  ctx.putImageData(id,0,0); return c.toDataURL();
}
function b64FromArr(arr){ return arrToCanvas2D(arr); }
// render an array with a single shared [vmin,vmax] scale and a viridis-like
// colormap, so different heads are directly comparable.
function sharedScaleB64(arr, vmin, vmax){
  const h=arr.length, w=arr[0].length;
  const c=document.createElement('canvas'); c.width=w; c.height=h;
  const ctx=c.getContext('2d'); const id=ctx.createImageData(w,h);
  const rng=(vmax-vmin)||1e-12;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    let t=(arr[y][x]-vmin)/rng; t=t<0?0:(t>1?1:t);
    // viridis approximation
    const r=Math.round(255*(0.267+ 1.125*t*(1-t)+ t*(t<0.5? 1.692*(0.5-t): -0.208*(1-t))));
    const g=Math.round(255*(0.003+ t*(1.404-1.437*t)));
    const b=Math.round(255*(0.329+ t*(0.693*(0.5-Math.abs(t-0.5)) + 0.660*(1-t))));
    const i=(y*w+x)*4;
    id.data[i]=r; id.data[i+1]=g; id.data[i+2]=b; id.data[i+3]=255;
  }
  ctx.putImageData(id,0,0); return c.toDataURL();
}
function rgbToB64(rgb){
  const h=rgb.length, w=rgb[0].length;
  const c=document.createElement('canvas'); c.width=w; c.height=h;
  const ctx=c.getContext('2d'); const id=ctx.createImageData(w,h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){ const i=(y*w+x)*4; const px=rgb[y][x];
    id.data[i]=px[0]*255; id.data[i+1]=px[1]*255; id.data[i+2]=px[2]*255; id.data[i+3]=255; }
  ctx.putImageData(id,0,0); return c.toDataURL();
}
</script></body></html>"""


def _serve():
    import uvicorn

    host = os.environ.get("EXPLORER_HOST", "0.0.0.0")
    port = int(os.environ.get("EXPLORER_PORT", "8765"))
    print(f"\n  Model Explorer: http://{host}:{port}  (LAN: http://<this-machine-ip>:{port}/)\n")
    uvicorn.run(app, host=host, port=port, log_level="info")


def main():
    # warm the model so the first request isn't slow
    get_model()
    get_diffusion()
    _serve()


if __name__ == "__main__":
    main()
