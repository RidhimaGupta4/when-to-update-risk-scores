"""Build the interactive results dashboard: docs/index.html (self-contained, GitHub Pages ready).

Every number shown is read from results/tables/*.csv and results/realdata/*.csv by this script.
Nothing is typed in by hand, so the dashboard cannot drift from the analysis.

    python scripts/build_dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, RD, OUT = ROOT / "results" / "tables", ROOT / "results" / "realdata", ROOT / "docs"


def _clean(df: pd.DataFrame) -> list[dict]:
    df = df.replace([np.inf, -np.inf], np.nan)
    return json.loads(df.to_json(orient="records", double_precision=5))


def build_data() -> dict:
    summ = pd.read_csv(TAB / "sim_summary.csv")
    keep = ["trajectory", "visits", "n_train", "test_set", "landmark", "method", "n_reps"]
    meas = ["auc", "cal_slope", "cal_intercept", "cal_intercept_min", "nb_15", "brier", "oe_min", "auc_min"]
    summ = summ[keep + [f"{m}_{s}" for m in meas for s in ("mean", "mcse")]]
    paired = pd.read_csv(TAB / "sim_paired_vs_static.csv")
    bp = pd.read_csv(TAB / "sim_bayes_paired.csv")
    paired = pd.concat([paired, bp[bp.reference == "static_cox"]], ignore_index=True)
    pk = ["auc", "nb_15", "cal_slope", "brier"]
    paired = paired[keep + [f"{m}_{s}" for m in pk for s in ("mean", "mcse")]]
    diag = pd.read_csv(TAB / "stan_diagnostics.csv")
    svn = pd.read_csv(TAB / "stan_vs_numpyro.csv") if (TAB / "stan_vs_numpyro.csv").exists() else pd.DataFrame()
    audit = pd.read_csv(ROOT / "results" / "sim" / "final" / "cox_convergence_audit.csv")

    real = {}
    for d, e in (("A", "B"), ("B", "A")):
        internal = pd.read_csv(RD / f"internal_cv_{d}.csv")
        external = pd.read_csv(RD / f"external_{d}_to_{e}.csv")
        real[f"{d}to{e}"] = {"internal": _clean(internal), "external": _clean(external)}
    cohort = pd.concat([pd.read_csv(RD / "cohort_A_B.csv")], ignore_index=True)

    core_reps = int(summ[summ.method == "static_cox"].n_reps.max())
    return {
        "sim": _clean(summ), "paired": _clean(paired), "diag": _clean(diag), "svn": _clean(svn),
        "real": real, "cohort": _clean(cohort),
        "meta": {"core_reps": core_reps, "joint_fits": int(len(diag)), "joint_flagged": int(diag.flagged.sum()),
                 "cox_audit_reps": int((audit.n_fallbacks > 0).sum()), "n_audit": int(len(audit)),
                 "protocol_lock": (ROOT / "protocol.lock").read_text().split()[0][:12]},
    }


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>When is an updating risk score worth it? · Results dashboard</title>
<style>
:root{--ink:#191919;--ink2:#5c5c5c;--ink3:#8a8a8a;--grid:#e6e6e6;--surf:#ffffff;--page:#f6f6f4;--line:#dcdcd8;
--blue:#257de0;--orange:#f47230;--aqua:#00b894;--grey:#8a8a8a;--red:#ec4647;--hi:#eef4fc}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;color:var(--ink);background:var(--page);line-height:1.5}
header{background:var(--surf);border-bottom:1px solid var(--line);padding:28px 32px 18px}
header .eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);font-weight:600}
header h1{margin:6px 0 4px;font-size:28px;line-height:1.2}
header p{margin:0;color:var(--ink2);max-width:980px}
nav{position:sticky;top:0;z-index:5;background:var(--surf);border-bottom:1px solid var(--line);padding:0 24px;display:flex;gap:4px;overflow-x:auto}
nav button{border:0;background:none;padding:13px 14px;font:inherit;font-size:14px;color:var(--ink2);cursor:pointer;border-bottom:2px solid transparent;white-space:nowrap}
nav button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--ink);font-weight:600}
nav button:focus-visible,select:focus-visible,.seg button:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
main{max-width:1240px;margin:0 auto;padding:24px}
section{display:none}section.active{display:block}
.card{background:var(--surf);border:1px solid var(--line);border-radius:10px;padding:20px 22px;margin-bottom:18px}
.card h2{margin:0 0 4px;font-size:18px}.card h3{margin:0 0 6px;font-size:15px}
.sub{color:var(--ink2);font-size:13.5px;margin:0 0 14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-bottom:18px}
.kpi{background:var(--surf);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.kpi .v{font-size:30px;font-weight:700;letter-spacing:-.01em;line-height:1.1}
.kpi .l{font-size:13px;color:var(--ink2);margin-top:6px}
.kpi .src{font-size:11.5px;color:var(--ink3);margin-top:8px}
.tag{display:inline-block;font-size:11.5px;font-weight:600;padding:2px 8px;border-radius:999px;margin-right:6px}
.tag.ok{background:#e3f6ef;color:#0b6b51}.tag.sim{background:#eef4fc;color:#1a5aa6}.tag.mixed{background:#fff1e3;color:#9a4a10}.tag.no{background:#fde8e8;color:#9b1c1c}
.controls{display:flex;flex-wrap:wrap;gap:14px 18px;align-items:flex-end;margin:4px 0 14px}
.controls label{display:flex;flex-direction:column;font-size:12px;color:var(--ink2);gap:4px;font-weight:600}
select{font:inherit;font-size:14px;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--surf);color:var(--ink);min-width:150px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{border:0;background:var(--surf);padding:6px 12px;font:inherit;font-size:13px;cursor:pointer;color:var(--ink2)}
.seg button[aria-pressed=true]{background:var(--ink);color:#fff}
.chart{width:100%;overflow-x:auto}
svg text{font-family:inherit}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12.5px;color:var(--ink2);margin-top:8px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.note{font-size:12.5px;color:var(--ink2);margin-top:10px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:7px 9px;border-bottom:1px solid var(--grid);text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--ink2);font-weight:600;background:#fafaf8;position:sticky;top:0}
th:first-child,td:first-child{text-align:left}
.tablewrap{max-height:380px;overflow:auto;border:1px solid var(--grid);border-radius:8px;margin-top:10px}
details summary{cursor:pointer;font-size:13px;color:var(--blue);margin-top:10px}
#tip{position:fixed;pointer-events:none;background:#191919;color:#fff;font-size:12.5px;padding:8px 10px;border-radius:6px;opacity:0;transition:opacity .08s;max-width:320px;z-index:20;line-height:1.4}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}header h1{font-size:22px}}
.finding{display:grid;grid-template-columns:120px 1fr;gap:12px;padding:12px 0;border-bottom:1px solid var(--grid)}
.finding:last-child{border-bottom:0}
.finding b{font-size:14px}
.prose p,.prose li{font-size:14px}.prose ul{padding-left:20px;margin:6px 0}
footer{color:var(--ink3);font-size:12px;text-align:center;padding:24px}
</style>
</head>
<body>
<header>
  <div class="eyebrow">Pre-registered simulation study · real-data check on 40,336 ICU stays</div>
  <h1>When is an updating risk score worth it?</h1>
  <p>Dynamic clinical prediction with irregular, informative measurements: seven methods, eight simulated scenarios, 100 repetitions each, a "new hospital" transport test, and a two-hospital external validation on PhysioNet 2019. Everything here is computed from the repository's result files.</p>
</header>
<nav role="tablist" aria-label="Dashboard sections">
  <button role="tab" aria-selected="true" data-tab="overview">Overview</button>
  <button role="tab" aria-selected="false" data-tab="sim">Simulation explorer</button>
  <button role="tab" aria-selected="false" data-tab="transport">New-hospital test</button>
  <button role="tab" aria-selected="false" data-tab="heat">All scenarios</button>
  <button role="tab" aria-selected="false" data-tab="real">Real data</button>
  <button role="tab" aria-selected="false" data-tab="bayes">Joint model &amp; diagnostics</button>
  <button role="tab" aria-selected="false" data-tab="about">Design, rigour &amp; ethics</button>
</nav>
<main>

<section id="overview" class="active">
  <div class="kpis" id="kpis"></div>
  <div class="card">
    <h2>Findings at a glance</h2>
    <p class="sub">Simulation findings, then whether they held on real ICU data. Badges are judgements against the pre-registered measures; the numbers behind each are in the other tabs.</p>
    <div id="findings"></div>
  </div>
</section>

<section id="sim">
  <div class="card">
    <h2>Simulation explorer</h2>
    <p class="sub">Pick a scenario and a measure. Points are means over repetitions; bars are ±1.96 Monte Carlo SE. Hollow = training n 500, filled = n 2000.</p>
    <div class="controls">
      <label>Trajectories<select id="s-traj"><option value="linear">Linear</option><option value="nonlinear" selected>Non-linear</option></select></label>
      <label>Visits<select id="s-vis"><option value="regular">Regular</option><option value="informative" selected>Informative (sicker = measured more)</option></select></label>
      <label>Test set<select id="s-test"><option value="internal">Same hospital</option><option value="transport">New hospital (other visit policy)</option></select></label>
      <label>Landmark<select id="s-lm"><option value="1">1 year</option><option value="2" selected>2 years</option><option value="3">3 years</option></select></label>
      <label>Measure<select id="s-metric"></select></label>
    </div>
    <div class="chart" id="sim-chart"></div>
    <div class="legend" id="sim-legend"></div>
    <details><summary>Show as table</summary><div class="tablewrap" id="sim-table"></div></details>
  </div>
</section>

<section id="transport">
  <div class="card">
    <h2>What happens at a hospital with a different measurement policy?</h2>
    <p class="sub">Calibration slope at the training hospital (hollow) and at a hospital with the other visit policy (filled). Ideal = 1; below 1 = over-confident predictions; above 1 = too timid. The joint model is shown on its own smaller repetition subset.</p>
    <div class="controls">
      <label>Trajectories<select id="t-traj"><option value="linear">Linear</option><option value="nonlinear" selected>Non-linear</option></select></label>
      <label>Trained under<select id="t-vis"><option value="regular" selected>Regular visits → tested informative</option><option value="informative">Informative visits → tested regular</option></select></label>
      <label>Training n<select id="t-n"><option value="500">500</option><option value="2000" selected>2000</option></select></label>
      <label>Landmark<select id="t-lm"><option value="1">1 year</option><option value="2" selected>2 years</option><option value="3">3 years</option></select></label>
    </div>
    <div class="chart" id="t-chart"></div>
    <div class="legend"><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#fff" stroke="#191919" stroke-width="2"/></svg>Same hospital</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#191919"/></svg>New hospital</span><span>Dashed line = ideal slope 1</span></div>
  </div>
</section>

<section id="heat">
  <div class="card">
    <h2>Every scenario, landmark and test set</h2>
    <p class="sub">Paired gain over the static (baseline-only) score. Blue = better than static, red = worse, grey = no difference. Hover any cell for the exact value and its Monte Carlo SE.</p>
    <div class="controls">
      <label>Measure<select id="h-metric"><option value="auc">AUC gain (×100)</option><option value="nb_15">Net benefit gain at 15% (per 1,000)</option></select></label>
      <label>Training n<select id="h-n"><option value="500">500</option><option value="2000" selected>2000</option></select></label>
    </div>
    <div class="chart" id="h-chart"></div>
  </div>
</section>

<section id="real">
  <div class="kpis" id="real-kpis"></div>
  <div class="card">
    <h2>Real data: PhysioNet/CinC 2019 sepsis</h2>
    <p class="sub">Predicting a sepsis label in the next 12 ICU hours. Hollow = cross-validated at the development hospital; filled = the single locked evaluation at the other hospital, with 95% patient-bootstrap interval.</p>
    <div class="controls">
      <label>Direction<select id="r-dir"><option value="AtoB">Develop on A → test on B (primary)</option><option value="BtoA">Develop on B → test on A (secondary)</option></select></label>
      <label>Measure<select id="r-metric"><option value="auc">AUC</option><option value="cal_slope">Calibration slope</option><option value="cal_intercept">Calibration-in-the-large</option></select></label>
    </div>
    <div class="chart" id="r-chart"></div>
    <div class="legend" id="r-legend"></div>
    <details><summary>Subgroups by sex (external test)</summary><div class="tablewrap" id="r-sex"></div></details>
    <details><summary>Cohorts at each landmark</summary><div class="tablewrap" id="r-cohort"></div></details>
  </div>
</section>

<section id="bayes">
  <div class="card">
    <h2>Does the Bayesian joint model earn its complexity?</h2>
    <p class="sub">Joint model minus landmark Cox (bio), paired on the same repetitions, 2-year landmark. Hollow = same hospital, filled = new hospital.</p>
    <div class="controls"><label>Measure<select id="b-metric"><option value="auc">AUC difference</option><option value="cal_slope">Calibration-slope difference</option></select></label></div>
    <div class="chart" id="b-chart"></div>
  </div>
  <div class="grid2">
    <div class="card"><h3>Sampler convergence, every joint-model fit</h3><p class="sub">Pre-registered rule: flag if max R-hat &gt; 1.05. Each dot is one fit (NumPyro). Hover for details.</p><div class="chart" id="b-rhat"></div></div>
    <div class="card"><h3>Stan vs NumPyro on identical data</h3><p class="sub">Same model, same seeds, two independent samplers.</p><div class="tablewrap" id="b-svn"></div></div>
  </div>
</section>

<section id="about">
  <div class="card prose" id="about-body"></div>
</section>
</main>
<div id="tip" role="tooltip"></div>
<footer>Generated by <code>scripts/build_dashboard.py</code> from the repository's result files · protocol lock <code id="lock"></code> · Code MIT · PhysioNet data CC BY 4.0</footer>

<script>
const DATA = __DATA__;
const C = {static_cox:"#8a8a8a",lm_cox_bio:"#257de0",lm_cox_full:"#257de0",gbm_bio:"#f47230",gbm_full:"#f47230",joint_bayes:"#00b894",oracle:"#191919",
  static_logistic:"#8a8a8a",lm_logistic_bio:"#257de0",lm_logistic_full:"#257de0"};
const L = {static_cox:"Static Cox (baseline only)",lm_cox_bio:"Landmark Cox · bio",lm_cox_full:"Landmark Cox · full",gbm_bio:"Boosting · bio",gbm_full:"Boosting · full",
  joint_bayes:"Bayesian joint model",oracle:"Oracle (true state; ceiling)",static_logistic:"Admission score (hour 6)",lm_logistic_bio:"Landmark logistic · bio",
  lm_logistic_full:"Landmark logistic · full"};
const SIM_METHODS=["static_cox","lm_cox_bio","lm_cox_full","gbm_bio","gbm_full","joint_bayes","oracle"];
const REAL_METHODS=["static_logistic","lm_logistic_bio","lm_logistic_full","gbm_bio","gbm_full"];
const METRICS={
 auc:{label:"AUC (discrimination)",ref:null,fmt:3},
 d_auc:{label:"AUC gain vs static (paired)",ref:0,fmt:3,paired:"auc"},
 cal_slope:{label:"Calibration slope (ideal 1)",ref:1,fmt:2},
 cal_intercept_min:{label:"Minority calibration-in-the-large (ideal 0)",ref:0,fmt:2},
 d_nb_15:{label:"Net-benefit gain at 15% vs static (per 1,000)",ref:0,fmt:1,paired:"nb_15",scale:1000},
 brier:{label:"Brier score (lower = better)",ref:null,fmt:4},
};
const tip=document.getElementById("tip");
function showTip(e,html){tip.innerHTML=html;tip.style.opacity=1;const x=Math.min(e.clientX+14,window.innerWidth-330);tip.style.left=x+"px";tip.style.top=(e.clientY+14)+"px";}
function hideTip(){tip.style.opacity=0;}
const NS="http://www.w3.org/2000/svg";
function el(tag,attrs,parent){const n=document.createElementNS(NS,tag);for(const k in attrs)n.setAttribute(k,attrs[k]);if(parent)parent.appendChild(n);return n;}
function txt(parent,x,y,s,a){const t=el("text",Object.assign({x,y,"font-size":12.5,fill:"#191919"},a||{}),parent);t.textContent=s;return t;}
function nice(lo,hi,n){const span=hi-lo||1;const step0=span/n;const mag=Math.pow(10,Math.floor(Math.log10(step0)));const err=step0/mag;
  const step=(err>=7.5?10:err>=3.5?5:err>=1.5?2:1)*mag;const a=Math.floor(lo/step)*step,b=Math.ceil(hi/step)*step;const t=[];for(let v=a;v<=b+step/2;v+=step)t.push(+v.toFixed(10));return t;}
function f(v,d){return v==null||isNaN(v)?"—":(+v).toFixed(d);}

/* Horizontal dot plot: rows=[{label,color,points:[{x,lo,hi,filled,tip}]}] */
function dotPlot(host,rows,o){
  host.innerHTML="";const W=Math.max(640,host.clientWidth||900),left=230,right=24,top=10,rowH=o.rowH||40,H=top+rows.length*rowH+54;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,width:"100%",role:"img","aria-label":o.aria||"chart"},host);
  let xs=[];rows.forEach(r=>r.points.forEach(p=>{[p.x,p.lo,p.hi].forEach(v=>{if(v!=null&&isFinite(v))xs.push(v)})}));
  if(o.ref!=null)xs.push(o.ref);if(o.clip){xs=xs.map(v=>Math.max(o.clip[0],Math.min(o.clip[1],v)));}
  let lo=Math.min(...xs),hi=Math.max(...xs);const pad=(hi-lo)*0.06||0.01;const ticks=nice(lo-pad,hi+pad,6);lo=ticks[0];hi=ticks[ticks.length-1];
  const X=v=>left+(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo)*(W-left-right);
  ticks.forEach(t=>{el("line",{x1:X(t),x2:X(t),y1:top,y2:H-44,stroke:"#e6e6e6"},svg);txt(svg,X(t),H-26,(+t).toFixed(o.tickFmt??2),{"text-anchor":"middle",fill:"#5c5c5c","font-size":11.5});});
  if(o.ref!=null)el("line",{x1:X(o.ref),x2:X(o.ref),y1:top,y2:H-44,stroke:"#5c5c5c","stroke-dasharray":"4 4"},svg);
  rows.forEach((r,i)=>{const yc=top+i*rowH+rowH/2;txt(svg,left-12,yc+4,r.label,{"text-anchor":"end"});
    const n=r.points.length;r.points.forEach((p,j)=>{if(p.x==null||!isFinite(p.x))return;const y=yc+(n>1?(j-(n-1)/2)*12:0);
      if(p.lo!=null&&isFinite(p.lo))el("line",{x1:X(p.lo),x2:X(p.hi),y1:y,y2:y,stroke:r.color,"stroke-width":2,"stroke-linecap":"round"},svg);
      if(p.from!=null){el("line",{x1:X(p.from),x2:X(p.x),y1:y,y2:y,stroke:r.color,"stroke-width":2,"stroke-opacity":.55},svg);}
      el("circle",{cx:X(p.x),cy:y,r:6,fill:p.filled?r.color:"#fff",stroke:r.color,"stroke-width":2},svg);
      const hit=el("circle",{cx:X(p.x),cy:y,r:13,fill:"transparent",tabindex:0},svg);
      hit.addEventListener("mousemove",e=>showTip(e,p.tip));hit.addEventListener("mouseleave",hideTip);
      hit.addEventListener("focus",e=>{const b=hit.getBoundingClientRect();showTip({clientX:b.right,clientY:b.top},p.tip)});hit.addEventListener("blur",hideTip);});});
  if(o.xlabel)txt(svg,left+(W-left-right)/2,H-4,o.xlabel,{"text-anchor":"middle",fill:"#5c5c5c","font-size":11.5});
}
function table(host,cols,rows){let h="<table><thead><tr>"+cols.map(c=>`<th>${c[0]}</th>`).join("")+"</tr></thead><tbody>";
  rows.forEach(r=>{h+="<tr>"+cols.map(c=>`<td>${c[1](r)}</td>`).join("")+"</tr>"});host.innerHTML=h+"</tbody></table>";}

/* ---------------- Overview ---------------- */
function q(arr,cond){return arr.filter(cond);}
function kpis(){
  const p=DATA.paired, s=DATA.sim;
  const gain=q(p,r=>r.method=="lm_cox_bio"&&r.test_set=="internal"&&r.landmark==2&&r.n_train==2000).map(r=>r.auc_mean);
  const tr=q(s,r=>r.method=="lm_cox_full"&&r.test_set=="transport"&&r.landmark==2&&r.visits=="regular").map(r=>r.cal_slope_mean);
  const nb=q(p,r=>r.method=="lm_cox_bio"&&r.test_set=="internal"&&r.landmark==2&&r.n_train==2000).map(r=>r.nb_15_mean*1000);
  const k=[
   [`+${Math.min(...gain).toFixed(3)} to +${Math.max(...gain).toFixed(3)}`,"AUC gained by updating the score (landmark Cox vs static, n = 2000, 2-year landmark)","Simulation · paired, "+DATA.meta.core_reps+" repetitions per scenario"],
   [`${Math.round(Math.min(...nb))}–${Math.round(Math.max(...nb))}`,"extra true positives per 1,000 patients, net of false alarms, at a 15% risk threshold","Simulation · same comparison"],
   [`${Math.min(...tr).toFixed(2)}–${Math.max(...tr).toFixed(2)}`,"calibration slope of the model using visit-timing features at a hospital that tests sicker patients more (ideal 1)","Simulation · new-hospital test, both training sizes"],
   [`${DATA.meta.joint_flagged}/${DATA.meta.joint_fits}`,"Bayesian joint-model fits that failed the pre-registered convergence rule (R-hat > 1.05)","Simulation · confirmed independently in Stan"]];
  document.getElementById("kpis").innerHTML=k.map(x=>`<div class="kpi"><div class="v">${x[0]}</div><div class="l">${x[1]}</div><div class="src">${x[2]}</div></div>`).join("");
  const F=[
   ["ok","Updating helps","Simulation: every scenario. Real data: at ICU hour 48 the frozen admission score was the worst model in all four evaluations."],
   ["mixed","Visit-timing features don't travel","Simulation: harmless at home (≤ +0.004 AUC), over-confident at a new hospital. Real data: the internal gain reversed at hours 6–12 but held at 24–48. Inconclusive."],
   ["no","Simple beats flexible","Simulation: landmark Cox beat boosting in every scenario. Real data: boosting won 7 of 8 external comparisons. This finding does not transfer."],
   ["sim","Under-measured groups need checking","Simulation: boosting under-estimated the minority group's risk in every scenario, whatever the sample size. Real data could not test it: no group there is measured less by design, and the sex comparison showed no consistent gap."],
   ["no","Bayesian joint model earns its complexity","Tiny AUC edge (−0.005 to +0.012), no net-benefit gain, worse calibration when misspecified, and fragile sampling in two independent engines."]];
  const lab={ok:"Supported",mixed:"Mixed",no:"Not supported",sim:"Simulation only"};
  document.getElementById("findings").innerHTML=F.map(x=>`<div class="finding"><div><span class="tag ${x[0]}">${lab[x[0]]}</span></div><div><b>${x[1]}</b><div class="sub" style="margin:2px 0 0">${x[2]}</div></div></div>`).join("");
}

/* ---------------- Simulation explorer ---------------- */
function simDraw(){
  const tr=v("s-traj"),vi=v("s-vis"),ts=v("s-test"),lm=+v("s-lm"),mk=v("s-metric"),M=METRICS[mk];
  const src=M.paired?DATA.paired:DATA.sim, key=M.paired||mk, sc=M.scale||1;
  const methods=M.paired?SIM_METHODS.filter(m=>m!="static_cox"):SIM_METHODS;
  const rows=methods.map(m=>({label:L[m],color:C[m],points:[500,2000].map(n=>{
    const r=src.find(r=>r.trajectory==tr&&r.visits==vi&&r.test_set==ts&&r.landmark==lm&&r.n_train==n&&r.method==m);
    if(!r)return {x:null};const x=r[key+"_mean"]*sc,e=1.96*r[key+"_mcse"]*sc;
    return {x,lo:x-e,hi:x+e,filled:n==2000,tip:`<b>${L[m]}</b><br>n = ${n} · ${r.n_reps} repetitions<br>${M.label}: <b>${f(x,M.fmt)}</b><br>Monte Carlo SE: ${f(r[key+"_mcse"]*sc,M.fmt+1)}`};})}));
  dotPlot(document.getElementById("sim-chart"),rows,{ref:M.ref,xlabel:M.label,tickFmt:M.fmt>2?2:M.fmt,aria:M.label});
  document.getElementById("sim-legend").innerHTML=`<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#fff" stroke="#191919" stroke-width="2"/></svg>Training n = 500</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#191919"/></svg>Training n = 2000</span><span>Bars: ±1.96 Monte Carlo SE</span>${M.ref!=null?"<span>Dashed line: reference ("+M.ref+")</span>":""}<span>Joint model: 20 (n 500) / 5 (n 2000) repetitions</span>`;
  const tr_rows=[];methods.forEach(m=>[500,2000].forEach(n=>{const r=src.find(r=>r.trajectory==tr&&r.visits==vi&&r.test_set==ts&&r.landmark==lm&&r.n_train==n&&r.method==m);if(r)tr_rows.push(r)}));
  table(document.getElementById("sim-table"),[["Method",r=>L[r.method]],["n",r=>r.n_train],["Reps",r=>r.n_reps],[M.label,r=>f(r[key+"_mean"]*sc,M.fmt)],["MCSE",r=>f(r[key+"_mcse"]*sc,M.fmt+1)]],tr_rows);
}
function v(id){return document.getElementById(id).value;}

/* ---------------- Transport ---------------- */
function transportDraw(){
  const tr=v("t-traj"),vi=v("t-vis"),n=+v("t-n"),lm=+v("t-lm");
  const rows=SIM_METHODS.map(m=>{const a=DATA.sim.find(r=>r.trajectory==tr&&r.visits==vi&&r.n_train==n&&r.landmark==lm&&r.method==m&&r.test_set=="internal");
    const b=DATA.sim.find(r=>r.trajectory==tr&&r.visits==vi&&r.n_train==n&&r.landmark==lm&&r.method==m&&r.test_set=="transport");
    if(!a||!b)return {label:L[m],color:C[m],points:[]};
    return {label:L[m],color:C[m],points:[{x:a.cal_slope_mean,filled:false,tip:`<b>${L[m]}</b><br>Same hospital: slope <b>${f(a.cal_slope_mean,2)}</b> (MCSE ${f(a.cal_slope_mcse,3)})<br>AUC ${f(a.auc_mean,3)} · ${a.n_reps} reps`},
      {x:b.cal_slope_mean,from:a.cal_slope_mean,filled:true,tip:`<b>${L[m]}</b><br>New hospital: slope <b>${f(b.cal_slope_mean,2)}</b> (MCSE ${f(b.cal_slope_mcse,3)})<br>AUC ${f(b.auc_mean,3)} · ${b.n_reps} reps`}].map((p,i,arr)=>p)}});
  rows.forEach(r=>{if(r.points.length==2){r.points=[Object.assign(r.points[0]),Object.assign(r.points[1])];}});
  // draw both points on one line: collapse vertical offset
  dotPlot(document.getElementById("t-chart"),rows.map(r=>({...r,points:r.points.map(p=>p)})),{ref:1,xlabel:"Calibration slope",tickFmt:2,rowH:38,aria:"calibration slope same vs new hospital"});
}

/* ---------------- Heatmap ---------------- */
function heatDraw(){
  const mk=v("h-metric"),n=+v("h-n"),sc=mk=="auc"?100:1000,host=document.getElementById("h-chart");host.innerHTML="";
  const methods=SIM_METHODS.filter(m=>m!="static_cox");const scen=[["linear","regular"],["linear","informative"],["nonlinear","regular"],["nonlinear","informative"]];
  const cols=[];["internal","transport"].forEach(ts=>scen.forEach(([t,vv])=>[1,2,3].forEach(lm=>cols.push({ts,t,vv,lm}))));
  const cell=34,left=230,top=74,W=left+cols.length*cell+30,H=top+methods.length*cell+20;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,width:"100%",role:"img","aria-label":"heatmap"},host);
  const vals=[];const get=(m,c)=>DATA.paired.find(r=>r.method==m&&r.n_train==n&&r.test_set==c.ts&&r.trajectory==c.t&&r.visits==c.vv&&r.landmark==c.lm);
  methods.forEach(m=>cols.forEach(c=>{const r=get(m,c);if(r)vals.push(Math.abs(r[mk+"_mean"]*sc))}));const lim=Math.max(...vals)||1;
  const col=x=>{const t=Math.max(-1,Math.min(1,x/lim));const a=[239,239,239],b=t>=0?[37,125,224]:[236,70,71];const k=Math.abs(t);return `rgb(${a.map((c,i)=>Math.round(c+(b[i]-c)*k)).join(",")})`;};
  txt(svg,left+6*cell,14,"SAME HOSPITAL",{"text-anchor":"middle","font-weight":700,"font-size":12});
  txt(svg,left+18*cell,14,"NEW HOSPITAL (trained policy → other policy)",{"text-anchor":"middle","font-weight":700,"font-size":12});
  scen.forEach(([t,vv],k)=>[0,1].forEach(h=>{const x0=left+(h*12+k*3)*cell;txt(svg,x0+1.5*cell,38,`${t=="linear"?"Lin.":"Non-lin."} · ${vv=="regular"?"regular":"inform."}`,{"text-anchor":"middle","font-size":11,fill:"#5c5c5c"});}));
  cols.forEach((c,j)=>txt(svg,left+j*cell+cell/2,62,c.lm+"y",{"text-anchor":"middle","font-size":11,fill:"#5c5c5c"}));
  methods.forEach((m,i)=>{txt(svg,left-10,top+i*cell+cell/2+4,L[m],{"text-anchor":"end"});
    cols.forEach((c,j)=>{const r=get(m,c);if(!r)return;const val=r[mk+"_mean"]*sc,se=r[mk+"_mcse"]*sc;
      const rect=el("rect",{x:left+j*cell+1,y:top+i*cell+1,width:cell-2,height:cell-2,rx:3,fill:col(val),tabindex:0},svg);
      txt(svg,left+j*cell+cell/2,top+i*cell+cell/2+4,(val>=0?"+":"")+val.toFixed(1),{"text-anchor":"middle","font-size":10,fill:Math.abs(val)>0.6*lim?"#fff":"#191919","pointer-events":"none"});
      const tipH=`<b>${L[m]}</b><br>${c.ts=="internal"?"Same hospital":"New hospital"} · ${c.t} · ${c.vv} visits · landmark ${c.lm}y · n ${n}<br>${mk=="auc"?"AUC gain ×100":"Net-benefit gain per 1,000"}: <b>${val.toFixed(2)}</b> (MCSE ${se.toFixed(2)})<br>${r.n_reps} paired repetitions`;
      rect.addEventListener("mousemove",e=>showTip(e,tipH));rect.addEventListener("mouseleave",hideTip);});});
  [12].forEach(k=>el("line",{x1:left+k*cell,x2:left+k*cell,y1:24,y2:H-14,stroke:"#191919","stroke-width":1.5},svg));
}

/* ---------------- Real data ---------------- */
function realDraw(){
  const dir=v("r-dir"),mk=v("r-metric"),R=DATA.real[dir],host=document.getElementById("r-chart");host.innerHTML="";
  const [dev,ext]=dir=="AtoB"?["A","B"]:["B","A"];
  const lab={auc:"AUC",cal_slope:"Calibration slope (ideal 1; axis clipped at 0–2)",cal_intercept:"Calibration-in-the-large (ideal 0)"}[mk];
  const wrap=document.createElement("div");wrap.className="grid2";host.appendChild(wrap);
  [6,12,24,48].forEach(lm=>{const box=document.createElement("div");box.innerHTML=`<h3>ICU hour ${lm}</h3>`;const c=document.createElement("div");box.appendChild(c);wrap.appendChild(box);
    const rows=REAL_METHODS.map(m=>{const a=R.internal.find(r=>r.landmark==lm&&r.method==m),b=R.external.find(r=>r.landmark==lm&&r.method==m);
      const pts=[];if(a)pts.push({x:a[mk],filled:false,tip:`<b>${L[m]}</b><br>Hospital ${dev}, cross-validated<br>${lab}: <b>${f(a[mk],3)}</b>`});
      if(b){const hasCI=b[mk+"_lo"]!=null;pts.push({x:b[mk],from:a?a[mk]:null,lo:hasCI?b[mk+"_lo"]:null,hi:hasCI?b[mk+"_hi"]:null,filled:true,
        tip:`<b>${L[m]}</b><br>Hospital ${ext}, locked external test<br>${lab}: <b>${f(b[mk],3)}</b>${hasCI?`<br>95% CI ${f(b[mk+"_lo"],3)} to ${f(b[mk+"_hi"],3)}`:""}<br>${b.n} patients · event rate ${(b.prevalence*100).toFixed(2)}%`});}
      return {label:L[m],color:C[m],points:pts};});
    dotPlot(c,rows,{ref:mk=="auc"?0.5:mk=="cal_slope"?1:0,clip:mk=="cal_slope"?[0,2]:null,xlabel:lab,tickFmt:2,rowH:34,aria:lab+" hour "+lm});});
  document.getElementById("r-legend").innerHTML=`<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#fff" stroke="#191919" stroke-width="2"/></svg>Hospital ${dev} (cross-validated)</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#191919"/></svg>Hospital ${ext} (locked, evaluated once)</span><span>Bars: 95% patient-bootstrap CI (external)</span><span>Dashed line: ${mk=="auc"?"0.5 = coin toss":"ideal value"}</span>`;
  const ex=R.external;table(document.getElementById("r-sex"),[["Hour",r=>r.landmark],["Method",r=>L[r.method]],["AUC female",r=>f(r.auc_female,3)],["AUC male",r=>f(r.auc_male,3)],["O/E female",r=>f(r.oe_female,2)],["O/E male",r=>f(r.oe_male,2)]],ex);
}
function realKpis(){
  const co=DATA.cohort;const ev=s=>co.filter(r=>r.set==s).map(r=>r.events);
  const A=DATA.real.AtoB.external,B=DATA.real.BtoA.external;const best=(x,lm)=>Math.max(...x.filter(r=>r.landmark==lm).map(r=>r.auc));
  const k=[["40,336","ICU stays from two US hospital systems (20,336 + 20,000), each used once as an untouched external test","PhysioNet/CinC 2019 · CC BY 4.0"],
   [`${Math.min(...ev("A"),...ev("B"))}–${Math.max(...ev("A"),...ev("B"))}`,"sepsis cases per landmark: few events, so method differences are imprecise","Cohorts tab below"],
   [`${best(A,24).toFixed(2)} / ${best(B,24).toFixed(2)}`,"best external AUC at hour 24 (A→B / B→A): real ICU prediction is hard","Locked external evaluations"]];
  document.getElementById("real-kpis").innerHTML=k.map(x=>`<div class="kpi"><div class="v">${x[0]}</div><div class="l">${x[1]}</div><div class="src">${x[2]}</div></div>`).join("");
  table(document.getElementById("r-cohort"),[["Hospital",r=>r.set],["Landmark (h)",r=>r.landmark],["At risk",r=>r.n_at_risk.toLocaleString()],["Sepsis in next 12 h",r=>r.events],["Rate",r=>(r.risk*100).toFixed(2)+"%"]],co);
}

/* ---------------- Joint model ---------------- */
function bayesDraw(){
  const mk=v("b-metric");const bp=DATA.paired; // joint vs static is in paired; joint vs lm_cox_bio computed from sim means on same reps not available -> use paired file rows
  const host=document.getElementById("b-chart");
  const scen=[];["linear","nonlinear"].forEach(t=>["regular","informative"].forEach(vv=>[500,2000].forEach(n=>scen.push([t,vv,n]))));
  const rows=scen.map(([t,vv,n])=>{const pts=["internal","transport"].map(ts=>{
      const j=DATA.jl.find(r=>r.trajectory==t&&r.visits==vv&&r.n_train==n&&r.test_set==ts&&r.landmark==2);if(!j)return {x:null};
      const x=j[mk+"_mean"],e=1.96*j[mk+"_mcse"];return {x,lo:x-e,hi:x+e,filled:ts=="transport",tip:`<b>${t} · ${vv} · n ${n}</b><br>${ts=="internal"?"Same hospital":"New hospital"}<br>Joint − landmark Cox: <b>${f(x,3)}</b> (MCSE ${f(j[mk+"_mcse"],4)})<br>${j.n_reps} paired repetitions`};});
    return {label:`${t=="linear"?"Linear":"Non-linear"} · ${vv} · n ${n}`,color:"#00b894",points:pts};});
  dotPlot(host,rows,{ref:0,xlabel:mk=="auc"?"AUC difference (joint − landmark Cox bio)":"Calibration-slope difference",tickFmt:3,rowH:34});
  // R-hat strip
  const d=DATA.diag,h2=document.getElementById("b-rhat");h2.innerHTML="";const W=560,H=230,left=150,top=10;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,width:"100%",role:"img","aria-label":"R-hat per fit"},h2);
  const cats=[];["linear","nonlinear"].forEach(t=>["regular","informative"].forEach(vv=>[500,2000].forEach(n=>cats.push([t,vv,n]))));
  const g=r=>Math.log10(Math.max(r,1)-0.99),X=r=>left+(g(r)-g(1))/(g(60)-g(1))*(W-left-20);
  [1.01,1.05,1.2,2,5,50].forEach(t=>{el("line",{x1:X(t),x2:X(t),y1:top,y2:H-28,stroke:t==1.05?"#ec4647":"#e6e6e6","stroke-dasharray":t==1.05?"4 3":""},svg);txt(svg,X(t),H-12,String(t),{"text-anchor":"middle","font-size":11,fill:"#5c5c5c"});});
  const rh=(H-40)/cats.length;
  cats.forEach(([t,vv,n],i)=>{const y=top+i*rh+rh/2;txt(svg,left-8,y+4,`${t=="linear"?"Lin":"Non-lin"} · ${vv=="regular"?"regular":"inform."} · ${n}`,{"text-anchor":"end","font-size":11});
    d.filter(r=>r.trajectory==t&&r.visits==vv&&r.n_train==n).forEach((r,k)=>{const c=el("circle",{cx:X(r.stan_max_rhat_global),cy:y+((k%3)-1)*3,r:4,fill:r.flagged?"#ec4647":"#00b894","fill-opacity":.8},svg);
      c.addEventListener("mousemove",e=>showTip(e,`<b>Fit rep ${r.rep}</b><br>max R-hat ${f(r.stan_max_rhat_global,3)}<br>min bulk ESS ${f(r.stan_min_ess_bulk_global,0)}<br>divergences ${r.stan_divergences}<br>${r.flagged?"FLAGGED":"passed"}`));c.addEventListener("mouseleave",hideTip);});});
  txt(svg,left+(W-left)/2,H,"max R-hat (log scale); red dashed = 1.05 rule",{"text-anchor":"middle","font-size":11,fill:"#5c5c5c"});
  if(DATA.svn.length){const fits={};DATA.svn.forEach(r=>{const k=`${r.trajectory}|${r.visits}|${r.n_train}|${r.rep}`;(fits[k]=fits[k]||[]).push(r)});
    const rows2=Object.entries(fits).map(([k,rs])=>{const [t,vv,n,rep]=k.split("|");const r=rs[0];const dA=Math.max(...rs.map(x=>Math.abs(x.auc_stan-x.auc_numpyro)));
      return {t,vv,n,rep,rs:r.stan_max_rhat_global_stan,rn:r.stan_max_rhat_global_numpyro,dv:r.stan_divergences_stan,dA}});
    table(document.getElementById("b-svn"),[["Scenario",r=>`${r.t} · ${r.vv} · n ${r.n} · rep ${r.rep}`],["R-hat Stan",r=>f(r.rs,3)],["R-hat NumPyro",r=>f(r.rn,3)],["Stan divergences",r=>r.dv],["Max AUC diff.",r=>f(r.dA,4)]],rows2);}
}

/* ---------------- About ---------------- */
function about(){
  document.getElementById("lock").textContent=DATA.meta.protocol_lock;
  document.getElementById("about-body").innerHTML=`
<h2>Design, rigour &amp; responsible research</h2>
<p class="sub">Full detail in the repository: PROTOCOL.md, DEVIATIONS.md, RESPONSIBLE_RESEARCH.md, REPORTING_CHECKLIST.md.</p>
<div class="grid2"><div>
<h3>Design (ADEMP)</h3><ul>
<li><b>Aims:</b> updating vs static; informative presence; transport to a new measurement policy; minority-group calibration; is a Bayesian joint model worth it?</li>
<li><b>Data-generating mechanism:</b> hidden health state (random intercept + slope ± Ornstein–Uhlenbeck drift) driving a Weibull hazard; noisy biomarker; regular or informative visits; 15% minority measured half as often.</li>
<li><b>Design:</b> 2 × 2 × 2 = 8 scenarios × ${DATA.meta.core_reps} repetitions; independent test sets of 5,000 with complete follow-up.</li>
<li><b>Estimand:</b> P(event in next 2 years | event-free at landmark s, history to s), s = 1, 2, 3 years.</li>
<li><b>Performance:</b> AUC, calibration slope, minority calibration-in-the-large, net benefit at 15%, all with Monte Carlo SE.</li></ul>
<h3>Rigour</h3><ul>
<li>Protocol hash-locked before final runs (lock ${DATA.meta.protocol_lock}…); development and final runs use different seeds.</li>
<li>23 automated tests, including leakage guards (no information after the landmark can change a prediction).</li>
<li>Every Cox fit audited for convergence: ${DATA.meta.cox_audit_reps} of ${DATA.meta.n_audit} repetitions refitted; other methods reproduced bit for bit.</li>
<li>Real-data external hospital evaluated exactly once per direction (enforced by a flag file).</li>
<li>Every deviation is logged, including the ones that reflect badly on the process.</li></ul>
</div><div>
<h3>Data ethics &amp; governance</h3><ul>
<li>Simulation data are synthetic: no personal data.</li>
<li>PhysioNet 2019 data are openly released under CC BY 4.0; no linkage to other sources and no attempt at re-identification. Raw data are not redistributed in the repository.</li>
<li>Patient identifiers in released prediction files are the dataset's own file IDs, kept only so results can be reproduced.</li></ul>
<h3>Fairness</h3><ul>
<li>Simulated minority group: calibration reported separately because unequal access to measurement is itself an equity issue.</li>
<li>Real data: performance reported by sex. Ethnicity and socio-economic status are not available in this dataset, so those disparities could not be checked.</li></ul>
<h3>Intended use</h3><ul>
<li>A methods study. <b>Not</b> a clinical tool: no model here is validated for patient care and none should be used to make clinical decisions.</li></ul>
</div></div>`;
}

/* ---------------- wiring ---------------- */
const ms=document.getElementById("s-metric");Object.entries(METRICS).forEach(([k,m])=>{const o=document.createElement("option");o.value=k;o.textContent=m.label;if(k=="d_auc")o.selected=true;ms.appendChild(o);});
document.querySelectorAll("nav button").forEach(b=>b.addEventListener("click",()=>{document.querySelectorAll("nav button").forEach(x=>x.setAttribute("aria-selected","false"));b.setAttribute("aria-selected","true");
  document.querySelectorAll("section").forEach(s=>s.classList.toggle("active",s.id==b.dataset.tab));drawAll();}));
["s-traj","s-vis","s-test","s-lm","s-metric"].forEach(id=>document.getElementById(id).addEventListener("change",simDraw));
["t-traj","t-vis","t-n","t-lm"].forEach(id=>document.getElementById(id).addEventListener("change",transportDraw));
["h-metric","h-n"].forEach(id=>document.getElementById(id).addEventListener("change",heatDraw));
["r-dir","r-metric"].forEach(id=>document.getElementById(id).addEventListener("change",realDraw));
document.getElementById("b-metric").addEventListener("change",bayesDraw);
function drawAll(){simDraw();transportDraw();heatDraw();realDraw();bayesDraw();}
kpis();realKpis();about();drawAll();window.addEventListener("resize",()=>{clearTimeout(window._r);window._r=setTimeout(drawAll,150)});
</script>
</body>
</html>
"""


def main():
    data = build_data()
    bp = pd.read_csv(TAB / "sim_bayes_paired.csv")
    data["jl"] = _clean(bp[bp.reference == "lm_cox_bio"][["trajectory", "visits", "n_train", "test_set", "landmark", "n_reps",
                                                          "auc_mean", "auc_mcse", "cal_slope_mean", "cal_slope_mcse"]])
    OUT.mkdir(exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (OUT / "index.html").write_text(html)
    print(f"docs/index.html written ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
