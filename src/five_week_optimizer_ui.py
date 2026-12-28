"""Interactive 'My Team & 1-5 Week Planner' tab assets for five-week.html.

Provides editorial CSS, HTML markup, and a self-contained client-side JavaScript
FPL transfer, lineup, captaincy, and wildcard/free-hit optimizer that operates
directly on the embedded ``reportData`` JSON payload in ``five-week.html``.
"""
from __future__ import annotations

DEFAULT_FPL_WORKER_URL = "https://danielfindley-chatbot.danielfindley.workers.dev"

OPTIMIZER_CSS = r'''
/* === Top View Switcher (Floating Segmented Dock) === */
.page-tabs{
  display:inline-flex;justify-content:center;gap:4px;margin:20px 0 4px;
  padding:5px;background:var(--surface);border:1px solid var(--border);
  border-radius:14px;box-shadow:var(--shadow-card);flex-wrap:wrap;
}
.page-tab{
  border:1px solid transparent;background:transparent;color:var(--ink-2);
  padding:10px 22px;border-radius:10px;font:600 13.5px/1 var(--font-sans);
  cursor:pointer;display:inline-flex;align-items:center;gap:9px;
  transition:all .16s ease;
}
.page-tab:hover{color:var(--ink)}
.page-tab.active{
  background:var(--surface-2);border-color:var(--border-strong);color:#fff;
  box-shadow:0 4px 14px rgba(0,0,0,.35);
}
.page-tab .pill{
  font:700 10px/1 var(--font-mono);padding:3px 7px;border-radius:999px;
  background:var(--mint-soft);color:var(--mint);letter-spacing:.03em;
}
.view-pane[hidden]{display:none}

/* === Command Studio Panel === */
.opt-panel{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-lg);
  padding:24px 28px;margin-bottom:22px;box-shadow:var(--shadow-card);
}
.opt-top{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
.opt-id-group{display:flex;gap:8px;align-items:center;flex:1 1 300px;max-width:440px}
.opt-id-group input{
  flex:1;height:44px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--well);color:var(--ink);padding:0 15px;
  font:600 14px var(--font-mono);outline:0;transition:border-color .15s,box-shadow .15s;
}
.opt-id-group input::placeholder{font-family:var(--font-sans);font-weight:500;color:var(--ink-3)}
.opt-id-group input:focus{border-color:var(--mint);box-shadow:0 0 0 3px rgba(34,197,94,.12)}

.btn{
  height:42px;padding:0 16px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--surface-2);color:var(--ink);font:600 13px/1 var(--font-sans);
  cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:7px;
  white-space:nowrap;transition:all .15s ease;
}
.btn:hover{border-color:rgba(255,255,255,.26);background:#1e2530;color:#fff}
.btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.btn-ghost{background:transparent;border-color:var(--border);color:var(--ink-2)}
.btn-ghost:hover{border-color:var(--border-strong);background:rgba(255,255,255,.04);color:var(--ink)}
.btn-accent{background:#f1f5f9;border-color:#f1f5f9;color:#0b0e11;font-weight:700}
.btn-accent:hover{background:#fff;border-color:#fff;color:#0b0e11;transform:translateY(-1px)}
.btn-sm{height:32px;padding:0 12px;font-size:12px;border-radius:8px}
.opt-top-actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center}

.opt-status{font-size:13px;color:var(--ink-2);margin-top:12px;min-height:20px;line-height:1.45}
.opt-status b{color:var(--ink)}
.opt-status.err{color:var(--rose)}
.opt-status.ok{color:#4ade80}

/* Team Identity Ribbon */
.team-banner{
  display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;justify-content:space-between;
  margin-top:18px;padding:14px 18px;border-radius:12px;
  background:linear-gradient(90deg,rgba(34,197,94,.08),rgba(255,255,255,.02) 60%);
  border:1px solid rgba(34,197,94,.2);
}
.team-id-left{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
.team-banner strong{color:#fff;font-size:16px;font-weight:800;letter-spacing:-.02em}
.team-meta{color:var(--ink-2);font-size:12.5px}
.team-meta b{color:var(--ink);font-family:var(--font-mono);font-weight:600}
.team-fin{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.fin-pill{
  display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:8px;
  background:var(--well);border:1px solid var(--border);font-size:12px;color:var(--ink-2);
}
.fin-pill b{font-family:var(--font-mono);color:var(--ink)}
.fin-pill input{
  width:56px;border:0;border-bottom:1px dashed var(--border-strong);background:transparent;
  color:var(--mint);font:700 12.5px var(--font-mono);outline:0;text-align:right;padding:1px 2px;
}
.fin-pill input:focus{border-bottom-color:var(--mint)}

/* Clean Pill Optimizer Controls Dock */
.opt-controls{
  display:flex;flex-wrap:wrap;gap:16px 22px;align-items:flex-end;
  margin-top:20px;padding-top:20px;border-top:1px solid var(--border);
}
.ctl-group{display:flex;flex-direction:column;gap:7px}
.ctl-label{
  font:700 10.5px/1 var(--font-sans);text-transform:uppercase;
  letter-spacing:.1em;color:var(--ink-3);
}
.seg{
  display:inline-flex;padding:3px;border:1px solid var(--border);
  border-radius:10px;background:var(--well);gap:2px;
}
.seg button{
  border:0;background:transparent;color:var(--ink-2);padding:0 12px;height:34px;
  border-radius:7px;font:600 12.5px/1 var(--font-sans);cursor:pointer;white-space:nowrap;
  transition:all .14s ease;
}
.seg button:hover{color:var(--ink);background:rgba(255,255,255,.04)}
.seg button.on{
  background:var(--surface-2);color:#fff;
  box-shadow:0 1px 0 rgba(255,255,255,.08) inset,0 2px 8px rgba(0,0,0,.35);
}
.seg.mono button{font-family:var(--font-mono);padding:0 11px;font-size:12px}
.num-input{
  width:96px;height:40px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--well);color:var(--ink);padding:0 12px;
  font:700 13.5px var(--font-mono);outline:0;
}
.num-input:focus{border-color:var(--mint)}
.opt-run-wrap{margin-left:auto;display:flex;gap:10px;align-items:center}
.btn-optimize{
  height:44px;padding:0 26px;font:800 14px/1 var(--font-sans);letter-spacing:-.01em;
  border-radius:11px;background:var(--mint);border:1px solid #4ade80;color:#052e16;
  box-shadow:0 8px 24px rgba(34,197,94,.25);cursor:pointer;
}
.btn-optimize:hover{background:#4ade80;border-color:#86efac;color:#052e16;transform:translateY(-1px);box-shadow:0 12px 28px rgba(34,197,94,.32)}

/* === Editorial KPI Strip === */
.opt-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:20px}
.opt-kpi{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-md);
  padding:20px 22px;box-shadow:var(--shadow-card);position:relative;overflow:hidden;
}
.opt-kpi span{display:block;font:700 10.5px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.1em;color:var(--ink-3)}
.opt-kpi strong{
  display:block;font:700 28px/1.15 var(--font-mono);color:#fff;
  margin-top:9px;letter-spacing:-.02em;font-variant-numeric:tabular-nums;
}
.opt-kpi small{display:block;font-size:12px;color:var(--ink-2);margin-top:6px}
.opt-kpi.gain{border-color:rgba(34,197,94,.28);background:linear-gradient(180deg,rgba(34,197,94,.07),var(--surface) 75%)}
.opt-kpi.gain strong{color:#4ade80}
.opt-kpi.gold strong{color:var(--gold)}
.opt-kpi.warn strong{color:var(--gold)}

/* === Plan Switcher + Week Timeline === */
.plan-bar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;margin-bottom:14px}
.plan-chips{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.chip{
  border:1px solid var(--border-strong);background:var(--surface);color:var(--ink-2);
  padding:8px 15px;border-radius:999px;font:600 12px/1 var(--font-sans);cursor:pointer;
  transition:all .14s ease;
}
.chip:hover{color:var(--ink);border-color:rgba(255,255,255,.25)}
.chip.on{background:var(--mint-soft);border-color:var(--mint-line);color:#4ade80}

.timeline{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-bottom:22px}
.gw-card{
  background:var(--surface);border:1px solid var(--border);border-radius:14px;
  padding:16px 18px;cursor:pointer;text-align:left;position:relative;overflow:hidden;
  transition:border-color .16s,transform .16s,background .16s;box-shadow:var(--shadow-card);
}
.gw-card:hover{border-color:var(--border-strong);transform:translateY(-1px)}
.gw-card.active{
  border-color:var(--mint-line);
  background:linear-gradient(180deg,rgba(34,197,94,.11),var(--surface) 72%);
}
.gw-card.active::before{
  content:"";position:absolute;left:0;right:0;top:0;height:3px;background:var(--mint);
}
.gw-card-head{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px}
.gw-card-head b{font:800 14px/1 var(--font-sans);letter-spacing:-.01em;color:#fff}
.gw-card-pts{font:700 18px/1 var(--font-mono);color:var(--gold);font-variant-numeric:tabular-nums}
.gw-card-pts small{font:600 10px/1 var(--font-sans);color:var(--ink-3);text-transform:uppercase;margin-left:3px}
.gw-card-cap{font-size:12px;color:var(--ink-2);margin-bottom:10px}
.gw-card-cap strong{color:var(--ink);font-weight:700}
.gw-move{
  font-size:12px;padding:6px 9px;border-radius:8px;background:var(--well);
  border:1px solid var(--border);margin-top:6px;line-height:1.4;
  display:flex;flex-wrap:wrap;align-items:center;gap:4px;
}
.gw-move .out{color:#fb7185;font-weight:600}
.gw-move .in{color:#4ade80;font-weight:700}
.gw-move .tag{margin-left:auto;padding:2px 6px;border-radius:5px;font:700 10px/1 var(--font-mono)}
.gw-move .tag.ft{background:var(--mint-soft);color:#4ade80}
.gw-move .tag.hit{background:var(--rose-soft);color:#fb7185}
.gw-roll{font-size:12px;color:var(--ink-3);font-style:italic;margin-top:4px}

/* === Asymmetric Studio Workspace: Pitch (Left) + Dual-Tab Inspector (Right) === */
.pitch-layout{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1.08fr);gap:22px;align-items:start}
.pitch-box,.squad-panel{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-lg);
  padding:22px 24px;box-shadow:var(--shadow-card);
}
.pitch-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:16px;flex-wrap:wrap}
.pitch-head h3{font:800 16px/1.2 var(--font-sans);letter-spacing:-.02em;color:#fff}
.pitch-meta{font-size:12.5px;color:var(--ink-2)}
.pitch-meta b{color:var(--gold);font-family:var(--font-mono)}

/* Stadium Pitch */
.fh-pitch{
  position:relative;border-radius:14px;padding:22px 12px 24px;
  background:
    radial-gradient(ellipse 90% 55% at 50% 8%,rgba(52,211,153,.16),transparent 65%),
    repeating-linear-gradient(180deg,#123523 0,#123523 48px,#0f2d1e 48px,#0f2d1e 96px);
  border:1px solid rgba(52,211,153,.24);
  box-shadow:inset 0 0 40px rgba(0,0,0,.35);
  overflow:hidden;display:flex;flex-direction:column;gap:18px;
}
.fh-lines{position:absolute;inset:12px;border:1px solid rgba(255,255,255,.13);border-radius:6px;pointer-events:none}
.fh-half{position:absolute;left:0;right:0;top:50%;border-top:1px solid rgba(255,255,255,.13)}
.fh-circle{position:absolute;left:50%;top:50%;width:82px;height:82px;margin:-41px 0 0 -41px;border:1px solid rgba(255,255,255,.13);border-radius:50%}
.fh-box-top{position:absolute;left:50%;top:0;width:44%;height:14%;transform:translateX(-50%);border:1px solid rgba(255,255,255,.12);border-top:0;border-radius:0 0 4px 4px}
.fh-box-bot{position:absolute;left:50%;bottom:0;width:44%;height:14%;transform:translateX(-50%);border:1px solid rgba(255,255,255,.12);border-bottom:0;border-radius:4px 4px 0 0}
.fh-row{position:relative;z-index:1;display:flex;justify-content:space-evenly;gap:6px;flex-wrap:nowrap}
.fh-p{
  width:112px;max-width:21%;text-align:center;cursor:pointer;position:relative;
  padding:6px 4px;border-radius:10px;transition:transform .14s ease,background .14s ease;
}
.fh-p:hover{background:rgba(255,255,255,.09);transform:translateY(-2px)}
.fh-p.locked{box-shadow:inset 0 0 0 1.5px var(--sky);background:rgba(56,189,248,.14)}
.fh-p.forced-sell{box-shadow:inset 0 0 0 1.5px var(--rose);background:rgba(244,63,94,.16)}
.fh-p.new-in{box-shadow:inset 0 0 0 1.5px var(--mint);background:rgba(34,197,94,.18)}
.fh-shirt{position:relative;width:44px;height:44px;margin:0 auto 5px}
.fh-kit{width:44px;height:44px;display:block;filter:drop-shadow(0 4px 7px rgba(0,0,0,.45))}
.fh-badge{
  position:absolute;right:-6px;top:-4px;min-width:19px;height:19px;border-radius:999px;
  background:var(--gold);color:#0b0e11;font:800 10px/1 var(--font-sans);
  display:grid;place-items:center;padding:0 4px;box-shadow:0 2px 6px rgba(0,0,0,.55);
}
.fh-badge.vice{background:#cbd5e1;color:#0b0e11}
.fh-flag{
  position:absolute;left:-5px;top:-4px;width:17px;height:17px;border-radius:999px;
  background:var(--rose);color:#fff;font:800 10px/1 var(--font-sans);display:grid;place-items:center;
  box-shadow:0 2px 6px rgba(0,0,0,.5);
}
.fh-flag.warn{background:var(--gold);color:#0b0e11}
.fh-card-plate{
  border-radius:7px;overflow:hidden;border:1px solid rgba(255,255,255,.1);
  background:rgba(11,14,17,.84);backdrop-filter:blur(6px);
  box-shadow:0 4px 12px rgba(0,0,0,.35);
}
.fh-name{
  font:700 11.5px/1.2 var(--font-sans);color:#f8fafc;padding:3px 5px 1px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.fh-fix{
  font:500 9.5px/1.2 var(--font-sans);color:var(--ink-2);padding:0 5px 2px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.fh-pts{
  font:700 11.5px/1.25 var(--font-mono);color:var(--gold);
  background:rgba(255,255,255,.06);padding:2px 5px;font-variant-numeric:tabular-nums;
}

/* Dugout Bench */
.fh-bench-label{
  font:700 10.5px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.1em;
  color:var(--ink-3);margin:18px 2px 10px;display:flex;justify-content:space-between;align-items:center;
}
.fh-bench{
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;
  background:var(--well);border:1px solid var(--border);border-radius:12px;padding:12px 10px;
}
.fh-bench .fh-p{width:auto;max-width:none}

/* === Right Inspector Panel (My Squad / Top Players Toggle) === */
.inspector-head{
  display:flex;justify-content:space-between;align-items:center;gap:12px;
  margin-bottom:14px;flex-wrap:wrap;
}
.inspector-tabs{
  display:inline-flex;padding:3px;border-radius:10px;background:var(--well);
  border:1px solid var(--border);gap:2px;
}
.inspector-tab{
  border:0;background:transparent;color:var(--ink-2);padding:8px 14px;
  border-radius:7px;font:700 12.5px/1 var(--font-sans);cursor:pointer;
  transition:all .14s ease;white-space:nowrap;
}
.inspector-tab:hover{color:var(--ink)}
.inspector-tab.on{background:var(--surface-2);color:#fff;box-shadow:0 2px 8px rgba(0,0,0,.35)}

.top-filters{
  display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px;
}
.top-search{
  flex:1 1 150px;height:34px;border-radius:8px;border:1px solid var(--border-strong);
  background:var(--well);color:var(--ink);padding:0 11px;font:500 12.5px var(--font-sans);outline:0;
}
.top-search:focus{border-color:var(--mint)}
.mini-seg{display:inline-flex;padding:2px;border-radius:8px;background:var(--well);border:1px solid var(--border);gap:1px}
.mini-seg button{
  border:0;background:transparent;color:var(--ink-2);padding:0 9px;height:28px;
  border-radius:6px;font:700 11px/1 var(--font-sans);cursor:pointer;white-space:nowrap;
}
.mini-seg button:hover{color:var(--ink)}
.mini-seg button.on{background:var(--surface-2);color:#fff}

.squad-table-wrap{
  overflow:auto;max-height:600px;border:1px solid var(--border);
  border-radius:12px;background:var(--well);
}
.squad-tbl{width:100%;min-width:460px;border-collapse:collapse;font-size:12.5px}
.squad-tbl th{
  position:sticky;top:0;z-index:2;background:var(--surface-2);color:var(--ink-3);
  font:700 10px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.08em;
  padding:11px 8px;border-bottom:1px solid var(--border-strong);text-align:right;
}
.squad-tbl th:first-child{text-align:left;padding-left:12px}
.squad-tbl th.cur-gw{color:var(--mint)}
.squad-tbl td{
  padding:9.5px 8px;border-bottom:1px solid var(--border);text-align:right;
  font-variant-numeric:tabular-nums;vertical-align:middle;
}
.squad-tbl td:first-child{text-align:left;padding-left:12px}
.squad-tbl td.cur-gw{background:rgba(34,197,94,.055)}
.squad-tbl tbody tr:hover td{background:rgba(255,255,255,.03)}
.squad-tbl .p-cell{display:flex;align-items:center;gap:9px}
.p-name-main{font-weight:700;color:var(--ink);font-size:13px;line-height:1.25}
.p-name-sub{font-size:11px;color:var(--ink-3);margin-top:1px;font-family:var(--font-mono)}
.pos-tag{
  display:inline-grid;place-items:center;width:31px;height:20px;border-radius:5px;
  font:700 9.5px/1 var(--font-mono);flex-shrink:0;
}
.pos-tag.GK{background:rgba(192,132,252,.16);color:#d8b4fe}
.pos-tag.DEF{background:rgba(52,211,153,.15);color:#6ee7b7}
.pos-tag.MID{background:rgba(56,189,248,.15);color:#7dd3fc}
.pos-tag.FWD{background:rgba(251,191,36,.16);color:#fcd34d}

.act-btns{display:inline-flex;gap:4px;align-items:center}
.act-btn{
  border:1px solid var(--border-strong);background:var(--surface-2);color:var(--ink-2);
  border-radius:6px;padding:4px 7px;font:700 10.5px/1 var(--font-sans);cursor:pointer;
  transition:all .12s ease;
}
.act-btn:hover{color:#fff;border-color:rgba(255,255,255,.28)}
.act-btn.lock-on{background:var(--sky-soft);border-color:rgba(56,189,248,.45);color:var(--sky)}
.act-btn.sell-on{background:var(--rose-soft);border-color:rgba(244,63,94,.45);color:#fb7185}
.act-btn.apply-btn{
  background:var(--mint-soft);border-color:var(--mint-line);color:#4ade80;
  padding:5px 10px;font-size:11px;
}
.act-btn.apply-btn:hover{background:var(--mint);color:#052e16;border-color:var(--mint)}
.owned-pill{
  display:inline-block;padding:3px 8px;border-radius:999px;
  background:rgba(255,255,255,.06);color:var(--ink-2);font:700 10px/1 var(--font-sans);
}
.rank-num{font:600 11px/1 var(--font-mono);color:var(--ink-3);width:18px;display:inline-block;text-align:right;margin-right:2px}

/* === Swap & Bring-In Dialog === */
#swapModal{width:min(560px,calc(100% - 28px))}
.swap-search{
  width:100%;height:40px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--well);color:var(--ink);padding:0 14px;
  font:500 13.5px var(--font-sans);margin-bottom:12px;outline:0;
}
.swap-search:focus{border-color:var(--mint)}
.swap-list{max-height:380px;overflow:auto;border:1px solid var(--border);border-radius:12px;background:var(--well)}
.swap-item{
  display:flex;justify-content:space-between;align-items:center;gap:12px;width:100%;
  border:0;border-bottom:1px solid var(--border);background:transparent;color:var(--ink);
  padding:11px 14px;cursor:pointer;text-align:left;font:inherit;font-size:13px;
  transition:background .12s;
}
.swap-item:last-child{border-bottom:0}
.swap-item:hover{background:rgba(34,197,94,.08)}
.swap-item:disabled{opacity:.42;cursor:not-allowed}
.swap-item .meta{display:block;font-size:11.5px;color:var(--ink-2);margin-top:2px}
.swap-item .pts{font:700 13.5px var(--font-mono);color:var(--gold);white-space:nowrap;text-align:right}
.swap-item .delta{display:block;font:700 11px var(--font-mono);margin-top:2px}
.swap-item .delta.pos{color:#4ade80}
.swap-item .delta.neg{color:#fb7185}

.opt-empty{
  text-align:center;padding:56px 28px;background:var(--surface);
  border:1px dashed var(--border-strong);border-radius:var(--radius-lg);color:var(--ink-2);
}
.opt-empty h3{color:#fff;margin-bottom:8px;font-size:18px;font-weight:700;letter-spacing:-.02em}
.opt-empty p{max-width:520px;margin:0 auto;font-size:14px;line-height:1.6}
.opt-note{font-size:12px;color:var(--ink-3);margin-top:14px;line-height:1.55}
.opt-note b{color:var(--ink-2)}

@media(max-width:1060px){.pitch-layout{grid-template-columns:1fr}}
@media(max-width:740px){
  .opt-panel{padding:18px 16px}
  .pitch-box,.squad-panel{padding:16px}
  .opt-kpis{grid-template-columns:repeat(2,1fr)}
  .opt-kpi strong{font-size:22px}
  .opt-run-wrap{margin-left:0;width:100%}
  .btn-optimize{width:100%}
  .fh-p{width:84px}
  .fh-name,.fh-pts{font-size:10px}
}
'''

OPTIMIZER_HTML = r'''
  <section class="view-pane" id="paneMyTeam" hidden>
    <div class="opt-panel">
      <div class="opt-top">
        <div class="opt-id-group">
          <input id="fplTeamId" type="text" inputmode="numeric" pattern="[0-9]*" placeholder="Enter FPL Team ID (e.g. 123456)" aria-label="FPL Team ID">
          <button class="btn btn-accent" id="btnLoadTeam" type="button">Load Team</button>
        </div>
        <div class="opt-top-actions">
          <button class="btn btn-ghost" id="btnLoadBest" type="button" title="Load an optimal 15-man £100m squad template">Load £100m Template</button>
          <button class="btn btn-ghost" id="btnResetSquad" type="button" hidden title="Revert manual swaps back to your loaded squad">Reset Squad</button>
          <button class="btn btn-ghost" id="btnResetConstraints" type="button" hidden title="Clear all lock and force-sell flags">Clear Locks</button>
        </div>
      </div>

      <div class="opt-status" id="optStatus">Enter your numeric FPL Team ID from <b>fantasy.premierleague.com/entry/YOUR_ID/event/…</b> or load a £100m template to begin.</div>
      <div class="team-banner" id="teamBanner" hidden></div>

      <div class="opt-controls">
        <div class="ctl-group">
          <span class="ctl-label">Mode</span>
          <div class="seg" id="modeSeg" role="group" aria-label="Planner mode">
            <button type="button" data-mode="transfers" class="on">Transfer Plan</button>
            <button type="button" data-mode="wildcard">Wildcard / FH</button>
          </div>
        </div>

        <div class="ctl-group">
          <span class="ctl-label">Horizon</span>
          <div class="seg mono" id="horizonSeg" role="group" aria-label="Optimization horizon">
            <button type="button" data-h="1">1W</button>
            <button type="button" data-h="2">2W</button>
            <button type="button" data-h="3">3W</button>
            <button type="button" data-h="4">4W</button>
            <button type="button" data-h="5" class="on">5W</button>
          </div>
        </div>

        <div class="ctl-group" id="maxTransfersGroup">
          <span class="ctl-label">Total Transfers</span>
          <div class="seg mono" id="maxTransfersSeg" role="group" aria-label="Maximum total transfers across horizon">
            <button type="button" data-mt="any" class="on">Any</button>
            <button type="button" data-mt="1">1</button>
            <button type="button" data-mt="2">2</button>
            <button type="button" data-mt="3">3</button>
            <button type="button" data-mt="4">4</button>
            <button type="button" data-mt="5">5</button>
            <button type="button" data-mt="6">6</button>
          </div>
        </div>

        <div class="ctl-group" id="ftGroup">
          <span class="ctl-label">Free Transfers</span>
          <div class="seg mono" id="ftSeg" role="group" aria-label="Starting free transfers">
            <button type="button" data-ft="0">0</button>
            <button type="button" data-ft="1" class="on">1</button>
            <button type="button" data-ft="2">2</button>
            <button type="button" data-ft="3">3</button>
            <button type="button" data-ft="4">4</button>
            <button type="button" data-ft="5">5</button>
          </div>
        </div>

        <div class="ctl-group" id="hitsGroup">
          <span class="ctl-label">Hits (-4)</span>
          <div class="seg" id="hitsSeg" role="group" aria-label="Allow point hits">
            <button type="button" data-hits="0">No Hits</button>
            <button type="button" data-hits="3" class="on">Allow -4</button>
          </div>
        </div>

        <div class="ctl-group" id="budgetGroup" hidden>
          <label class="ctl-label" for="budgetInput">Budget (£m)</label>
          <input class="num-input" id="budgetInput" type="number" step="0.1" min="80" max="130" value="100.0">
        </div>

        <div class="ctl-group">
          <span class="ctl-label">Scoring</span>
          <div class="seg" id="benchSeg" role="group" aria-label="Bench autosub scoring">
            <button type="button" data-bench="autosub" class="on">+ Autosubs</button>
            <button type="button" data-bench="xi">XI Only</button>
          </div>
        </div>

        <div class="opt-run-wrap">
          <button class="btn-optimize" id="btnOptimize" type="button">Optimize 5 Weeks</button>
        </div>
      </div>
    </div>

    <div id="optEmpty" class="opt-empty">
      <h3>Load Your Squad or Plan a Fresh Wildcard</h3>
      <p>Enter your FPL Team ID above to pull your 15-man squad, bank, and free transfers &mdash; set how many total transfers you want to spend across 1&ndash;5 gameweeks, or switch to <strong>Wildcard / FH</strong> to build from scratch.</p>
    </div>

    <div id="optWorkspace" hidden>
      <div class="opt-kpis" id="optKpis"></div>

      <div class="plan-bar" id="planBar" hidden>
        <div class="plan-chips" id="planChips"></div>
        <div class="plan-chips">
          <button class="btn btn-sm" id="btnApplyPlan" type="button" hidden>Apply GW1 Moves to My Squad</button>
        </div>
      </div>

      <div class="timeline" id="planTimeline"></div>

      <div class="pitch-layout">
        <div class="pitch-box">
          <div class="pitch-head">
            <h3 id="pitchTitle">GW Pitch</h3>
            <div class="pitch-meta" id="pitchMeta"></div>
          </div>
          <div class="fh-pitch" id="pitchRows"></div>
          <div class="fh-bench-label"><span>Bench · Autosub Order</span><span id="benchTotal"></span></div>
          <div class="fh-bench" id="pitchBench"></div>
          <div class="opt-note" id="pitchNote"></div>
        </div>

        <div class="squad-panel">
          <div class="inspector-head">
            <div class="inspector-tabs" id="inspectorTabs" role="tablist">
              <button type="button" class="inspector-tab on" data-itab="squad" id="itabSquad">My Squad (15)</button>
              <button type="button" class="inspector-tab" data-itab="top" id="itabTop">Top Players</button>
            </div>
            <span class="team-meta" id="squadValueMeta"></span>
          </div>

          <div class="top-filters" id="topFilters" hidden>
            <div class="mini-seg" id="topPosSeg">
              <button type="button" data-pos="" class="on">All</button>
              <button type="button" data-pos="GK">GK</button>
              <button type="button" data-pos="DEF">DEF</button>
              <button type="button" data-pos="MID">MID</button>
              <button type="button" data-pos="FWD">FWD</button>
            </div>
            <div class="mini-seg" id="topSortSeg">
              <button type="button" data-sort="gw" class="on" id="topSortGwBtn">This GW</button>
              <button type="button" data-sort="horizon" id="topSortHorBtn">5-GW</button>
            </div>
            <input class="top-search" id="topSearch" type="search" placeholder="Filter player or club…">
          </div>

          <div class="squad-table-wrap">
            <table class="squad-tbl" id="squadTable"></table>
          </div>
          <div class="opt-note" id="inspectorNote">Click any player shirt or score for their simulated distribution. Use <b>L</b> (Lock), <b>S</b> (Sell GW1), or <b>⇄</b> (Swap) to tailor your plan.</div>
        </div>
      </div>
    </div>
  </section>

<dialog id="swapModal">
  <div class="modal-head">
    <div><h2 id="swapTitle">Swap Player</h2><p id="swapSubtitle"></p></div>
    <button class="close" id="swapClose" aria-label="Close">×</button>
  </div>
  <div class="modal-body">
    <input class="swap-search" id="swapSearch" type="search" placeholder="Search replacement by name or club…">
    <div class="swap-list" id="swapList"></div>
  </div>
</dialog>
'''

# Pure solver module (shared by browser UI and Node unit tests!)
OPTIMIZER_SOLVER_JS = r'''
const FORMATIONS = [[3,4,3],[3,5,2],[4,3,3],[4,4,2],[4,5,1],[5,3,2],[5,4,1]];
const AUTOSUB_W = { vice: 0.0322, gk2: 0.0194, b1: 0.2603, b2: 0.0751, b3: 0.0165 };
const POS_QUOTA = { GK: 2, DEF: 5, MID: 5, FWD: 3 };
const POS_ORDER = ['GK', 'DEF', 'MID', 'FWD'];

function buildPlayerPool(reportObj) {
  const gwsList = reportObj.meta.gameweeks;
  const nGws = gwsList.length;
  const pool = new Map(); // fpl_id -> normalized player record
  const fotmobToFpl = new Map();
  const clubIds = new Map();
  let nextClubId = 0;
  const getClubId = (code) => {
    let cid = clubIds.get(code);
    if (cid === undefined) { cid = nextClubId++; clubIds.set(code, cid); }
    return cid;
  };
  const posCodeMap = { GK: 0, DEF: 1, MID: 2, FWD: 3 };
  let nextSlot = 0;

  for (const p of reportObj.players) {
    if (p.fpl_id == null) continue;
    const fid = Number(p.fpl_id);
    const xpts = gwsList.map(gw => {
      const w = p.weeks[String(gw)];
      return w ? Number(w.xpts || 0) : 0;
    });
    const fixtures = gwsList.map(gw => {
      const w = p.weeks[String(gw)];
      return w ? String(w.fixture || '') : '—';
    });
    const pos = p.position === 'GKP' ? 'GK' : p.position;
    const tShort = p.team_short || p.team.slice(0, 3).toUpperCase();
    const rec = {
      idx: nextSlot++,
      fpl_id: fid,
      fotmob_id: String(p.id),
      name: p.name,
      web_name: p.web_name || p.name,
      team: p.team,
      team_short: tShort,
      club_id: getClubId(tShort),
      position: pos,
      pos_code: posCodeMap[pos] ?? 2,
      price: Number(p.price ?? 5.0),
      price_t: Math.round(Number(p.price ?? 5.0) * 10),
      status: p.status || 'a',
      chance: p.chance ?? null,
      news: p.news || '',
      xpts,
      fixtures,
    };
    pool.set(fid, rec);
    fotmobToFpl.set(String(p.id), fid);
  }

  for (const e of (reportObj.fpl_extras || [])) {
    const fid = Number(e.fpl_id);
    if (pool.has(fid)) continue;
    const pos = e.position === 'GKP' ? 'GK' : e.position;
    const tShort = e.team_short || e.team.slice(0, 3).toUpperCase();
    pool.set(fid, {
      idx: nextSlot++,
      fpl_id: fid,
      fotmob_id: null,
      name: e.name,
      web_name: e.web_name || e.name,
      team: e.team,
      team_short: tShort,
      club_id: getClubId(tShort),
      position: pos,
      pos_code: posCodeMap[pos] ?? 2,
      price: Number(e.price ?? 4.5),
      price_t: Math.round(Number(e.price ?? 4.5) * 10),
      status: e.status || 'a',
      chance: e.chance ?? null,
      news: e.news || '',
      xpts: gwsList.map(() => 0),
      fixtures: gwsList.map(() => '—'),
    });
  }

  // Build flat lookup tables for zero-allocation hot-loop scoring
  const xptsByGw = Array.from({ length: nGws }, () => new Float64Array(nextSlot));
  const posByIdx = new Uint8Array(nextSlot);
  const priceByIdx = new Int16Array(nextSlot);
  const clubByIdx = new Uint8Array(nextSlot);
  const fplToIdx = new Map();
  for (const p of pool.values()) {
    fplToIdx.set(p.fpl_id, p.idx);
    posByIdx[p.idx] = p.pos_code;
    priceByIdx[p.idx] = p.price_t;
    clubByIdx[p.idx] = p.club_id;
    for (let g = 0; g < nGws; g++) xptsByGw[g][p.idx] = p.xpts[g];
  }
  pool._fast = { xptsByGw, posByIdx, priceByIdx, clubByIdx, fplToIdx, nClubs: nextClubId };
  return { pool, fotmobToFpl, gws: gwsList };
}

// Scratch buffers for zero-allocation evalWeekFast
const _g = new Float64Array(2);
const _d = new Float64Array(5);
const _m = new Float64Array(5);
const _f = new Float64Array(3);
const _b = new Float64Array(3);

function _sortDesc2(a) { if (a[1] > a[0]) { const t = a[0]; a[0] = a[1]; a[1] = t; } }
function _sortDesc3(a) {
  let t;
  if (a[1] > a[0]) { t = a[0]; a[0] = a[1]; a[1] = t; }
  if (a[2] > a[1]) { t = a[1]; a[1] = a[2]; a[2] = t; }
  if (a[1] > a[0]) { t = a[0]; a[0] = a[1]; a[1] = t; }
}
function _sortDesc5(a) {
  for (let i = 1; i < 5; i++) {
    const v = a[i];
    let j = i - 1;
    while (j >= 0 && a[j] < v) { a[j + 1] = a[j]; j--; }
    a[j + 1] = v;
  }
}

function evalWeekFast(squadIdx, gwIdx, fast, useBench) {
  const xw = fast.xptsByGw[gwIdx];
  const pos = fast.posByIdx;
  let gi = 0, di = 0, mi = 0, fi = 0;
  for (let i = 0; i < 15; i++) {
    const idx = squadIdx[i];
    const pc = pos[idx];
    const v = xw[idx];
    if (pc === 0) _g[gi++] = v;
    else if (pc === 1) _d[di++] = v;
    else if (pc === 2) _m[mi++] = v;
    else _f[fi++] = v;
  }
  _sortDesc2(_g);
  _sortDesc5(_d);
  _sortDesc5(_m);
  _sortDesc3(_f);

  const g0 = _g[0], g1 = _g[1];
  const d0 = _d[0], d1 = _d[1], d2 = _d[2], d3 = _d[3], d4 = _d[4];
  const m0 = _m[0], m1 = _m[1], m2 = _m[2], m3 = _m[3], m4 = _m[4];
  const f0 = _f[0], f1 = _f[1], f2 = _f[2];
  const dSum3 = d0 + d1 + d2, dSum4 = dSum3 + d3, dSum5 = dSum4 + d4;
  const mSum3 = m0 + m1 + m2, mSum4 = mSum3 + m3, mSum5 = mSum4 + m4;
  const fSum2 = f0 + f1, fSum3 = fSum2 + f2;

  // Top-2 (captain, vice) among {g0, d0, d1, m0, m1, f0} (exact for 1-FWD formations: 4-5-1, 5-4-1)
  let c1_1f = g0, c2_1f = -1e9;
  if (d0 > c1_1f) { c2_1f = c1_1f; c1_1f = d0; } else if (d0 > c2_1f) { c2_1f = d0; }
  if (d1 > c1_1f) { c2_1f = c1_1f; c1_1f = d1; } else if (d1 > c2_1f) { c2_1f = d1; }
  if (m0 > c1_1f) { c2_1f = c1_1f; c1_1f = m0; } else if (m0 > c2_1f) { c2_1f = m0; }
  if (m1 > c1_1f) { c2_1f = c1_1f; c1_1f = m1; } else if (m1 > c2_1f) { c2_1f = m1; }
  if (f0 > c1_1f) { c2_1f = c1_1f; c1_1f = f0; } else if (f0 > c2_1f) { c2_1f = f0; }

  // Top-2 including f1 (exact for >=2-FWD formations: 3-4-3, 3-5-2, 4-3-3, 4-4-2, 5-3-2)
  let c1_2f = c1_1f, c2_2f = c2_1f;
  if (f1 > c1_2f) { c2_2f = c1_2f; c1_2f = f1; } else if (f1 > c2_2f) { c2_2f = f1; }

  const g1Add = useBench ? 0.0194 * g1 : 0;
  const v2fAdd = useBench ? (c1_2f + 0.0322 * c2_2f + g1Add) : c1_2f;
  const v1fAdd = useBench ? (c1_1f + 0.0322 * c2_1f + g1Add) : c1_1f;

  let best = -1e9, eff;
  // 0: 3-4-3
  eff = g0 + dSum3 + mSum4 + fSum3 + v2fAdd;
  if (useBench) { _b[0] = d3; _b[1] = d4; _b[2] = m4; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  // 1: 3-5-2
  eff = g0 + dSum3 + mSum5 + fSum2 + v2fAdd;
  if (useBench) { _b[0] = d3; _b[1] = d4; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  // 2: 4-3-3
  eff = g0 + dSum4 + mSum3 + fSum3 + v2fAdd;
  if (useBench) { _b[0] = d4; _b[1] = m3; _b[2] = m4; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  // 3: 4-4-2
  eff = g0 + dSum4 + mSum4 + fSum2 + v2fAdd;
  if (useBench) { _b[0] = d4; _b[1] = m4; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  // 4: 4-5-1
  eff = g0 + dSum4 + mSum5 + f0 + v1fAdd;
  if (useBench) { _b[0] = d4; _b[1] = f1; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  // 5: 5-3-2
  eff = g0 + dSum5 + mSum3 + fSum2 + v2fAdd;
  if (useBench) { _b[0] = m3; _b[1] = m4; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  // 6: 5-4-1
  eff = g0 + dSum5 + mSum4 + f0 + v1fAdd;
  if (useBench) { _b[0] = m4; _b[1] = f1; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;

  return best;
}

function evalHorizonFast(squadIdx, gwIndices, fast, useBench) {
  let s = 0;
  for (let i = 0; i < gwIndices.length; i++) s += evalWeekFast(squadIdx, gwIndices[i], fast, useBench);
  return s;
}

function evalWeek(squadIds, gwIdx, pool, useBench = true) {
  const byPos = { GK: [], DEF: [], MID: [], FWD: [] };
  for (let i = 0; i < squadIds.length; i++) {
    const p = pool.get(squadIds[i]);
    if (p) byPos[p.position].push(p);
  }
  const cmp = (a, b) => (b.xpts[gwIdx] - a.xpts[gwIdx]) || (b.price_t - a.price_t) || (a.fpl_id - b.fpl_id);
  byPos.GK.sort(cmp);
  byPos.DEF.sort(cmp);
  byPos.MID.sort(cmp);
  byPos.FWD.sort(cmp);

  const gk1 = byPos.GK[0], gk2 = byPos.GK[1];
  let best = null;
  for (let fi = 0; fi < FORMATIONS.length; fi++) {
    const [nD, nM, nF] = FORMATIONS[fi];
    if (byPos.DEF.length < nD || byPos.MID.length < nM || byPos.FWD.length < nF) continue;
    const xi = [gk1];
    for (let i = 0; i < nD; i++) xi.push(byPos.DEF[i]);
    for (let i = 0; i < nM; i++) xi.push(byPos.MID[i]);
    for (let i = 0; i < nF; i++) xi.push(byPos.FWD[i]);

    let cap = xi[0], vice = xi[1];
    if (vice.xpts[gwIdx] > cap.xpts[gwIdx]) { const tmp = cap; cap = vice; vice = tmp; }
    let xiSum = cap.xpts[gwIdx] + vice.xpts[gwIdx];
    for (let i = 2; i < xi.length; i++) {
      const p = xi[i], v = p.xpts[gwIdx];
      xiSum += v;
      if (v > cap.xpts[gwIdx]) { vice = cap; cap = p; }
      else if (v > vice.xpts[gwIdx]) { vice = p; }
    }
    const benchOut = [];
    for (let i = nD; i < byPos.DEF.length; i++) benchOut.push(byPos.DEF[i]);
    for (let i = nM; i < byPos.MID.length; i++) benchOut.push(byPos.MID[i]);
    for (let i = nF; i < byPos.FWD.length; i++) benchOut.push(byPos.FWD[i]);
    benchOut.sort(cmp);

    const xiCap = xiSum + cap.xpts[gwIdx];
    const b1 = benchOut[0] ? benchOut[0].xpts[gwIdx] : 0;
    const b2 = benchOut[1] ? benchOut[1].xpts[gwIdx] : 0;
    const b3 = benchOut[2] ? benchOut[2].xpts[gwIdx] : 0;
    const g2 = gk2 ? gk2.xpts[gwIdx] : 0;
    const benchAdd = AUTOSUB_W.vice * vice.xpts[gwIdx] + AUTOSUB_W.gk2 * g2 + AUTOSUB_W.b1 * b1 + AUTOSUB_W.b2 * b2 + AUTOSUB_W.b3 * b3;
    const eff = useBench ? (xiCap + benchAdd) : xiCap;

    if (!best || eff > best.eff + 1e-9) {
      best = {
        eff,
        xiCap,
        benchAdd,
        formation: `${nD}-${nM}-${nF}`,
        xi,
        bench: [gk2, ...benchOut].filter(Boolean),
        captain: cap,
        vice,
      };
    }
  }
  return best;
}

function evalHorizon(squadIds, gwIndices, pool, useBench = true) {
  let eff = 0, xiCap = 0;
  for (let i = 0; i < gwIndices.length; i++) {
    const ev = evalWeek(squadIds, gwIndices[i], pool, useBench);
    eff += ev.eff;
    xiCap += ev.xiCap;
  }
  return { eff, xiCap };
}

function clubCounts(squadIds, pool) {
  const m = new Map();
  for (let i = 0; i < squadIds.length; i++) {
    const t = pool.get(squadIds[i]).team_short;
    m.set(t, (m.get(t) || 0) + 1);
  }
  return m;
}

function squadCost(squadIds, pool) {
  let s = 0;
  for (let i = 0; i < squadIds.length; i++) s += pool.get(squadIds[i]).price_t;
  return s;
}

function canonicalKey(squadIds) {
  return [...squadIds].sort((a, b) => a - b).join(',');
}

function buildCandidatesByPos(pool, gwIndices, lockedSet, excludedSet) {
  const allByPos = { GK: [], DEF: [], MID: [], FWD: [] };
  for (const p of pool.values()) {
    if (excludedSet.has(p.fpl_id) && !lockedSet.has(p.fpl_id)) continue;
    let hSum = 0, maxW = 0;
    for (const gi of gwIndices) {
      const v = p.xpts[gi] || 0;
      hSum += v;
      if (v > maxW) maxW = v;
    }
    allByPos[p.position].push({ p, hSum, maxW, ppm: hSum / Math.max(p.price, 3.5) });
  }
  const out = { GK: [], DEF: [], MID: [], FWD: [] };
  for (const pos of POS_ORDER) {
    const arr = allByPos[pos];
    const keep = new Set();
    const addTop = (list, n) => { for (let i = 0; i < Math.min(n, list.length); i++) keep.add(list[i].p.fpl_id); };
    for (const item of arr) if (lockedSet.has(item.p.fpl_id)) keep.add(item.p.fpl_id);
    addTop([...arr].sort((a, b) => b.hSum - a.hSum), pos === 'GK' ? 16 : 30);
    addTop([...arr].filter(x => x.hSum > 0.5).sort((a, b) => b.ppm - a.ppm), pos === 'GK' ? 12 : 20);
    for (const gi of gwIndices) {
      addTop([...arr].sort((a, b) => (b.p.xpts[gi] || 0) - (a.p.xpts[gi] || 0)), pos === 'GK' ? 6 : 12);
    }
    const byPrice = [...arr].sort((a, b) => (a.p.price_t - b.p.price_t) || (b.hSum - a.hSum));
    const perClubCheap = new Map();
    let cheapAdded = 0;
    for (const item of byPrice) {
      const c = perClubCheap.get(item.p.team_short) || 0;
      if (c < 2 && cheapAdded < 14) {
        keep.add(item.p.fpl_id);
        perClubCheap.set(item.p.team_short, c + 1);
        cheapAdded++;
      }
    }
    out[pos] = [...keep].map(id => pool.get(id)).sort((a, b) => {
      let sa = 0, sb = 0;
      for (const gi of gwIndices) { sa += a.xpts[gi] || 0; sb += b.xpts[gi] || 0; }
      return (sb - sa) || (a.price_t - b.price_t);
    });
  }
  return out;
}

function optimizeWildcard(pool, gwIndices, budgetTenths, opts = {}) {
  const lockedSet = new Set(opts.locked || []);
  const excludedSet = new Set(opts.excluded || []);
  const useBench = opts.useBench !== false;
  const fast = pool._fast;
  const nSlots = fast.posByIdx.length;
  const cands = buildCandidatesByPos(pool, gwIndices, lockedSet, excludedSet);

  const hSumMap = new Map();
  for (const pos of POS_ORDER) {
    for (const p of cands[pos]) {
      let s = 0;
      for (const gi of gwIndices) s += p.xpts[gi] || 0;
      hSumMap.set(p.fpl_id, s);
    }
  }

  function buildSeedSquad(seedPlayerId = null, preferValue = false) {
    const sq = [];
    const sqIdx = new Int16Array(15);
    const cc = new Uint8Array(fast.nClubs);
    const inSq = new Uint8Array(nSlots);
    const posCnt = { GK: 0, DEF: 0, MID: 0, FWD: 0 };

    const tryAdd = (p) => {
      if (!p || inSq[p.idx]) return false;
      if (posCnt[p.position] >= POS_QUOTA[p.position]) return false;
      if (cc[p.club_id] >= 3) return false;
      sqIdx[sq.length] = p.idx;
      sq.push(p.fpl_id);
      inSq[p.idx] = 1;
      posCnt[p.position]++;
      cc[p.club_id]++;
      return true;
    };

    for (const id of lockedSet) tryAdd(pool.get(id));
    if (seedPlayerId != null) tryAdd(pool.get(seedPlayerId));

    for (const pos of POS_ORDER) {
      const cheap = [...cands[pos]].sort((a, b) => (a.price_t - b.price_t) || (hSumMap.get(b.fpl_id) - hSumMap.get(a.fpl_id)));
      for (const p of cheap) {
        if (posCnt[pos] >= POS_QUOTA[pos]) break;
        tryAdd(p);
      }
    }
    if (sq.length !== 15) return null;
    let curCost = squadCost(sq, pool);
    if (curCost > budgetTenths) return null;

    for (let iter = 0; iter < 30; iter++) {
      const curScore = evalHorizonFast(sqIdx, gwIndices, fast, useBench);
      let bestMove = null, bestMetric = 1e-6;
      for (let i = 0; i < 15; i++) {
        const outId = sq[i];
        if (lockedSet.has(outId)) continue;
        const outP = pool.get(outId);
        const outIdx = outP.idx;
        const outClub = outP.club_id;
        const posList = cands[outP.position];
        for (let j = 0; j < posList.length; j++) {
          const inP = posList[j];
          if (inSq[inP.idx]) continue;
          const dc = inP.price_t - outP.price_t;
          if (curCost + dc > budgetTenths) continue;
          if (inP.club_id !== outClub && cc[inP.club_id] >= 3) continue;
          sqIdx[i] = inP.idx;
          const ns = evalHorizonFast(sqIdx, gwIndices, fast, useBench);
          sqIdx[i] = outIdx;
          const gain = ns - curScore;
          if (gain <= 1e-6) continue;
          const metric = preferValue ? (gain / Math.max(dc, 5)) : gain;
          if (metric > bestMetric) {
            bestMetric = metric;
            bestMove = { i, outP, inP, dc };
          }
        }
      }
      if (!bestMove) break;
      const { i, outP, inP, dc } = bestMove;
      inSq[outP.idx] = 0;
      inSq[inP.idx] = 1;
      cc[outP.club_id]--;
      cc[inP.club_id]++;
      sq[i] = inP.fpl_id;
      sqIdx[i] = inP.idx;
      curCost += dc;
    }
    return sq;
  }

  function localSearch(sqInit) {
    const sq = [...sqInit];
    const sqIdx = new Int16Array(15);
    const inSq = new Uint8Array(nSlots);
    const cc = new Uint8Array(fast.nClubs);
    let curCost = 0;
    for (let i = 0; i < 15; i++) {
      const p = pool.get(sq[i]);
      sqIdx[i] = p.idx;
      inSq[p.idx] = 1;
      cc[p.club_id]++;
      curCost += p.price_t;
    }
    let curScore = evalHorizonFast(sqIdx, gwIndices, fast, useBench);

    const shortCands = {};
    for (const pos of POS_ORDER) {
      const top = cands[pos].slice(0, pos === 'GK' ? 7 : 12);
      const cheap = [...cands[pos]].sort((a, b) => (a.price_t - b.price_t) || (hSumMap.get(b.fpl_id) - hSumMap.get(a.fpl_id))).slice(0, 4);
      const m = new Map();
      for (const p of [...top, ...cheap]) m.set(p.fpl_id, p);
      shortCands[pos] = [...m.values()];
    }

    for (let round = 0; round < 18; round++) {
      let improved = false;
      while (true) {
        let best1 = null, best1Score = curScore + 1e-6;
        for (let i = 0; i < 15; i++) {
          const outId = sq[i];
          if (lockedSet.has(outId)) continue;
          const outP = pool.get(outId);
          const outIdx = outP.idx;
          const outClub = outP.club_id;
          const posList = cands[outP.position];
          for (let j = 0; j < posList.length; j++) {
            const inP = posList[j];
            if (inSq[inP.idx]) continue;
            const newCost = curCost - outP.price_t + inP.price_t;
            if (newCost > budgetTenths) continue;
            if (inP.club_id !== outClub && cc[inP.club_id] >= 3) continue;
            sqIdx[i] = inP.idx;
            const ns = evalHorizonFast(sqIdx, gwIndices, fast, useBench);
            sqIdx[i] = outIdx;
            if (ns > best1Score) {
              best1Score = ns;
              best1 = { i, outP, inP, newCost };
            }
          }
        }
        if (!best1) break;
        inSq[best1.outP.idx] = 0;
        inSq[best1.inP.idx] = 1;
        cc[best1.outP.club_id]--;
        cc[best1.inP.club_id]++;
        sq[best1.i] = best1.inP.fpl_id;
        sqIdx[best1.i] = best1.inP.idx;
        curScore = best1Score;
        curCost = best1.newCost;
        improved = true;
      }

      let best2 = null, best2Score = curScore + 1e-6;
      for (let i = 0; i < 15; i++) {
        const out1Id = sq[i];
        if (lockedSet.has(out1Id)) continue;
        const out1 = pool.get(out1Id);
        const out1Idx = out1.idx;
        const out1Club = out1.club_id;
        const list1 = shortCands[out1.position];
        for (let j = i + 1; j < 15; j++) {
          const out2Id = sq[j];
          if (lockedSet.has(out2Id)) continue;
          const out2 = pool.get(out2Id);
          const out2Idx = out2.idx;
          const out2Club = out2.club_id;
          const list2 = shortCands[out2.position];
          const baseRem = budgetTenths - (curCost - out1.price_t - out2.price_t);
          for (let a = 0; a < list1.length; a++) {
            const in1 = list1[a];
            if (inSq[in1.idx]) continue;
            if (in1.price_t > baseRem - 38) continue;
            const t1 = in1.club_id;
            const c1Base = cc[t1] - (out1Club === t1 ? 1 : 0) - (out2Club === t1 ? 1 : 0) + 1;
            if (c1Base > 3) continue;
            sqIdx[i] = in1.idx;
            for (let b = 0; b < list2.length; b++) {
              const in2 = list2[b];
              if (in2.idx === in1.idx || inSq[in2.idx]) continue;
              const pairCost = in1.price_t + in2.price_t;
              if (pairCost > baseRem) continue;
              const t2 = in2.club_id;
              if (t2 === t1) {
                if (c1Base + 1 > 3) continue;
              } else {
                if (cc[t2] - (out1Club === t2 ? 1 : 0) - (out2Club === t2 ? 1 : 0) + 1 > 3) continue;
              }
              sqIdx[j] = in2.idx;
              const ns = evalHorizonFast(sqIdx, gwIndices, fast, useBench);
              if (ns > best2Score) {
                best2Score = ns;
                best2 = { i, j, out1, out2, in1, in2, newCost: curCost - out1.price_t - out2.price_t + pairCost };
              }
            }
            sqIdx[j] = out2Idx;
          }
          sqIdx[i] = out1Idx;
        }
      }
      if (best2) {
        inSq[best2.out1.idx] = 0;
        inSq[best2.out2.idx] = 0;
        inSq[best2.in1.idx] = 1;
        inSq[best2.in2.idx] = 1;
        cc[best2.out1.club_id]--;
        cc[best2.out2.club_id]--;
        cc[best2.in1.club_id]++;
        cc[best2.in2.club_id]++;
        sq[best2.i] = best2.in1.fpl_id;
        sq[best2.j] = best2.in2.fpl_id;
        sqIdx[best2.i] = best2.in1.idx;
        sqIdx[best2.j] = best2.in2.idx;
        curScore = best2Score;
        curCost = best2.newCost;
        improved = true;
      }
      if (!improved) break;
    }
    return { squad: sq, score: curScore, cost: curCost };
  }

  const topAttackers = [...cands.FWD.slice(0, 3), ...cands.MID.slice(0, 4)]
    .sort((a, b) => (hSumMap.get(b.fpl_id) - hSumMap.get(a.fpl_id)))
    .slice(0, 4);
  const seeds = [
    [null, false],
    [null, true],
    ...topAttackers.map(p => [p.fpl_id, true]),
    ...topAttackers.slice(0, 2).map(p => [p.fpl_id, false]),
  ];

  let bestRes = null;
  for (const [seedId, prefVal] of seeds) {
    const start = buildSeedSquad(seedId, prefVal);
    if (!start) continue;
    const res = localSearch(start);
    if (!bestRes || res.score > bestRes.score + 1e-6) bestRes = res;
  }
  if (!bestRes) return null;

  const weeks = gwIndices.map(gi => {
    const ev = evalWeek(bestRes.squad, gi, pool, useBench);
    return {
      gwIdx: gi,
      squad: [...bestRes.squad],
      moves: [],
      hits: 0,
      hitPenalty: 0,
      ftBefore: 0,
      ftAfter: 0,
      bankAfter: budgetTenths - bestRes.cost,
      eval: ev,
      netEff: ev.eff,
      netXiCap: ev.xiCap,
    };
  });
  return {
    mode: 'wildcard',
    squad: bestRes.squad,
    cost: bestRes.cost,
    bankEnd: budgetTenths - bestRes.cost,
    totalEff: weeks.reduce((s, w) => s + w.netEff, 0),
    totalXiCap: weeks.reduce((s, w) => s + w.netXiCap, 0),
    totalTransfers: 0,
    totalHits: 0,
    weeks,
  };
}

function optimizeTransferPlan(pool, initSquad, initBankTenths, initFt, gwIndices, opts = {}) {
  const lockedSet = new Set(opts.locked || []);
  const forceSellSet = new Set(opts.forceSell || []);
  const excludedSet = new Set(opts.excluded || []);
  const useBench = opts.useBench !== false;
  const maxTotalHits = Number(opts.maxTotalHits ?? 3);
  const maxTotalTransfers = opts.maxTotalTransfers == null ? null : Number(opts.maxTotalTransfers);
  const maxPerGw = Number(opts.maxPerGw ?? 3);
  const hitCost = Number(opts.hitCost ?? 4);
  const beamWidth = Number(opts.beamWidth ?? 16);
  const fast = pool._fast;
  const nSlots = fast.posByIdx.length;

  const cands = buildCandidatesByPos(pool, gwIndices, lockedSet, excludedSet);
  const H = gwIndices.length;

  function toIdxArr(sqIds) {
    const arr = new Int16Array(15);
    for (let i = 0; i < 15; i++) arr[i] = fast.fplToIdx.get(sqIds[i]);
    return arr;
  }

  function lookaheadFast(sqIdx, fromStep) {
    let s = 0;
    for (let k = fromStep; k < H; k++) s += evalWeekFast(sqIdx, gwIndices[k], fast, useBench);
    return s;
  }

  function stepCands(fromStep) {
    const remGws = gwIndices.slice(fromStep);
    const out = {};
    for (const pos of POS_ORDER) {
      const scored = cands[pos].map(p => {
        let s = 0;
        for (const gi of remGws) s += p.xpts[gi] || 0;
        return { p, s };
      });
      const top = [...scored].sort((a, b) => b.s - a.s).slice(0, pos === 'GK' ? 7 : 13);
      const cheap = [...scored].sort((a, b) => (a.p.price_t - b.p.price_t) || (b.s - a.s)).slice(0, 4);
      const m = new Map();
      for (const x of [...top, ...cheap]) m.set(x.p.fpl_id, x.p);
      out[pos] = [...m.values()];
    }
    return out;
  }

  const initIdx = toIdxArr(initSquad);
  let beam = [{
    squad: [...initSquad],
    sqIdx: initIdx,
    bank: initBankTenths,
    ft: initFt,
    hitsUsed: 0,
    transfersUsed: 0,
    accNetEff: 0,
    accNetXiCap: 0,
    soldEver: new Set(),
    churnPen: 0,
    history: [],
    priority: lookaheadFast(initIdx, 0),
  }];

  const workIdx = new Int16Array(15);
  const inSq = new Uint8Array(nSlots);
  const cc = new Uint8Array(fast.nClubs);

  for (let step = 0; step < H; step++) {
    const gi = gwIndices[step];
    const remGws = gwIndices.slice(step);
    const sc = stepCands(step);
    const nextMap = new Map();

    const consider = (state, newSq, newIdx, moves, newBank) => {
      const k = moves.length;
      if (maxTotalTransfers != null && state.transfersUsed + k > maxTotalTransfers) return;
      const hits = Math.max(0, k - state.ft);
      if (state.hitsUsed + hits > maxTotalHits) return;
      const hitPen = hits * hitCost;
      const ftNext = Math.min(5, Math.max(0, state.ft - k) + 1);
      const stepEff = evalWeekFast(newIdx, gi, fast, useBench);
      const accEff = state.accNetEff + stepEff - hitPen;
      const futureRem = step + 1 < H ? lookaheadFast(newIdx, step + 1) : 0;

      let forcePen = 0;
      if (step === 0 && forceSellSet.size > 0) {
        for (let q = 0; q < 15; q++) if (forceSellSet.has(newSq[q])) forcePen += 50;
      }
      let addChurn = 0.01 * k;
      for (let m = 0; m < k; m++) {
        if (state.soldEver.has(moves[m].inId)) addChurn += 0.8;
      }
      const totalChurn = state.churnPen + addChurn;
      const priority = accEff + futureRem - forcePen - totalChurn;
      const totalUsed = state.transfersUsed + k;
      const key = maxTotalTransfers != null
        ? `${canonicalKey(newSq)}|${ftNext}|${state.hitsUsed + hits}|${totalUsed}`
        : `${canonicalKey(newSq)}|${ftNext}|${state.hitsUsed + hits}`;
      const existing = nextMap.get(key);
      if (!existing || priority > existing.priority + 1e-6 || (Math.abs(priority - existing.priority) <= 1e-6 && newBank > existing.bank)) {
        const ev = evalWeek(newSq, gi, pool, useBench);
        const accXi = state.accNetXiCap + ev.xiCap - hitPen;
        const nextSold = k > 0 ? new Set(state.soldEver) : state.soldEver;
        for (let m = 0; m < k; m++) nextSold.add(moves[m].outId);
        nextMap.set(key, {
          squad: newSq,
          sqIdx: newIdx,
          bank: newBank,
          ft: ftNext,
          hitsUsed: state.hitsUsed + hits,
          transfersUsed: totalUsed,
          accNetEff: state.accNetEff + ev.eff - hitPen,
          accNetXiCap: accXi,
          soldEver: nextSold,
          churnPen: totalChurn,
          priority,
          history: [
            ...state.history,
            {
              gwIdx: gi,
              squad: newSq,
              moves,
              hits,
              hitPenalty: hitPen,
              ftBefore: state.ft,
              ftAfter: ftNext,
              bankAfter: newBank,
              eval: ev,
              netEff: ev.eff - hitPen,
              netXiCap: ev.xiCap - hitPen,
            },
          ],
        });
      }
    };

    for (const st of beam) {
      // 0. Roll FT
      consider(st, [...st.squad], new Int16Array(st.sqIdx), [], st.bank);

      const remBudget = maxTotalTransfers == null ? 99 : (maxTotalTransfers - st.transfersUsed);
      if (remBudget <= 0) continue;

      const sq = st.squad;
      inSq.fill(0);
      cc.fill(0);
      for (let i = 0; i < 15; i++) {
        const idx = st.sqIdx[i];
        workIdx[i] = idx;
        inSq[idx] = 1;
        cc[fast.clubByIdx[idx]]++;
      }

      // 1-transfer moves
      const oneMoves = [];
      if (maxPerGw >= 1 && remBudget >= 1 && st.hitsUsed + Math.max(0, 1 - st.ft) <= maxTotalHits) {
        for (let i = 0; i < 15; i++) {
          const outId = sq[i];
          if (lockedSet.has(outId)) continue;
          const outP = pool.get(outId);
          const outIdx = outP.idx;
          const outClub = outP.club_id;
          const fBonus = (step === 0 && forceSellSet.has(outId)) ? 50 : 0;
          const posList = cands[outP.position];
          for (let u = 0; u < posList.length; u++) {
            const inP = posList[u];
            if (inSq[inP.idx]) continue;
            const nb = st.bank + outP.price_t - inP.price_t;
            if (nb < 0) continue;
            if (inP.club_id !== outClub && cc[inP.club_id] >= 3) continue;
            workIdx[i] = inP.idx;
            const la = lookaheadFast(workIdx, step) + fBonus - (st.soldEver.has(inP.fpl_id) ? 0.8 : 0);
            oneMoves.push({ i, outId, inId: inP.fpl_id, inIdx: inP.idx, nb, la });
          }
          workIdx[i] = outIdx;
        }
        oneMoves.sort((a, b) => b.la - a.la);
        for (let m = 0; m < Math.min(14, oneMoves.length); m++) {
          const o = oneMoves[m];
          const nsq = [...sq];
          nsq[o.i] = o.inId;
          const nIdx = new Int16Array(st.sqIdx);
          nIdx[o.i] = o.inIdx;
          consider(st, nsq, nIdx, [{ outId: o.outId, inId: o.inId }], o.nb);
        }
      }

      // 2-transfer paired moves (incl. fund-raising downgrade + upgrade)
      if (maxPerGw >= 2 && remBudget >= 2 && st.hitsUsed + Math.max(0, 2 - st.ft) <= maxTotalHits) {
        const slotMeta = [];
        for (let i = 0; i < 15; i++) {
          const id = sq[i];
          if (lockedSet.has(id)) continue;
          const p = pool.get(id);
          let rem = 0;
          for (const rgi of remGws) rem += p.xpts[rgi] || 0;
          slotMeta.push({ i, p, rem, forced: forceSellSet.has(id) ? 1 : 0 });
        }
        const outSlotsSet = new Set();
        for (const x of [...slotMeta].sort((a, b) => (b.forced - a.forced) || (a.rem - b.rem)).slice(0, 7)) outSlotsSet.add(x.i);
        for (const x of [...slotMeta].sort((a, b) => b.p.price_t - a.p.price_t).slice(0, 4)) outSlotsSet.add(x.i);
        const outSlots = [...outSlotsSet].sort((a, b) => a - b);

        const twoMoves = [];
        for (let a = 0; a < outSlots.length; a++) {
          const i = outSlots[a];
          const out1 = pool.get(sq[i]);
          const out1Idx = out1.idx;
          const out1Club = out1.club_id;
          const fBonus1 = (step === 0 && forceSellSet.has(out1.fpl_id)) ? 50 : 0;
          const list1 = sc[out1.position];
          for (let b = a + 1; b < outSlots.length; b++) {
            const j = outSlots[b];
            const out2 = pool.get(sq[j]);
            const out2Idx = out2.idx;
            const out2Club = out2.club_id;
            const fBonus = fBonus1 + ((step === 0 && forceSellSet.has(out2.fpl_id)) ? 50 : 0);
            const list2 = sc[out2.position];
            const avail = st.bank + out1.price_t + out2.price_t;
            for (let u = 0; u < list1.length; u++) {
              const in1 = list1[u];
              if (inSq[in1.idx] || in1.price_t > avail - 38) continue;
              const t1 = in1.club_id;
              const c1Base = cc[t1] - (out1Club === t1 ? 1 : 0) - (out2Club === t1 ? 1 : 0) + 1;
              if (c1Base > 3) continue;
              const pen1 = st.soldEver.has(in1.fpl_id) ? 0.8 : 0;
              workIdx[i] = in1.idx;
              for (let v = 0; v < list2.length; v++) {
                const in2 = list2[v];
                if (in2.idx === in1.idx || inSq[in2.idx]) continue;
                const nb = avail - in1.price_t - in2.price_t;
                if (nb < 0) continue;
                const t2 = in2.club_id;
                if (t2 === t1) {
                  if (c1Base + 1 > 3) continue;
                } else {
                  if (cc[t2] - (out1Club === t2 ? 1 : 0) - (out2Club === t2 ? 1 : 0) + 1 > 3) continue;
                }
                workIdx[j] = in2.idx;
                const la = lookaheadFast(workIdx, step) + fBonus - pen1 - (st.soldEver.has(in2.fpl_id) ? 0.8 : 0);
                twoMoves.push({ i, j, out1Id: out1.fpl_id, in1Id: in1.fpl_id, in1Idx: in1.idx, out2Id: out2.fpl_id, in2Id: in2.fpl_id, in2Idx: in2.idx, nb, la });
              }
              workIdx[j] = out2Idx;
            }
            workIdx[i] = out1Idx;
          }
        }
        twoMoves.sort((a, b) => b.la - a.la);
        const topTwo = [];
        for (let m = 0; m < Math.min(10, twoMoves.length); m++) {
          const t = twoMoves[m];
          const nsq = [...sq];
          nsq[t.i] = t.in1Id;
          nsq[t.j] = t.in2Id;
          const nIdx = new Int16Array(st.sqIdx);
          nIdx[t.i] = t.in1Idx;
          nIdx[t.j] = t.in2Idx;
          const moves = [{ outId: t.out1Id, inId: t.in1Id }, { outId: t.out2Id, inId: t.in2Id }];
          consider(st, nsq, nIdx, moves, t.nb);
          if (m < 4) topTwo.push({ nsq, nIdx, moves, nb: t.nb });
        }

        // 3-transfer extension from top 4 two-transfer states when allowed
        if (maxPerGw >= 3 && remBudget >= 3 && st.hitsUsed + Math.max(0, 3 - st.ft) <= maxTotalHits && topTwo.length > 0) {
          const threeMoves = [];
          const w3 = new Int16Array(15);
          const in3Sq = new Uint8Array(nSlots);
          const cc3 = new Uint8Array(fast.nClubs);
          for (let m = 0; m < topTwo.length; m++) {
            const base = topTwo[m];
            const bSq = base.nsq;
            in3Sq.fill(0);
            cc3.fill(0);
            for (let q = 0; q < 15; q++) {
              const idx = base.nIdx[q];
              w3[q] = idx;
              in3Sq[idx] = 1;
              cc3[fast.clubByIdx[idx]]++;
            }
            const movedIn1 = base.moves[0].inId, movedIn2 = base.moves[1].inId;
            const baseFBonus = (step === 0)
              ? ((forceSellSet.has(base.moves[0].outId) ? 50 : 0) + (forceSellSet.has(base.moves[1].outId) ? 50 : 0))
              : 0;
            for (let k = 0; k < 15; k++) {
              const out3Id = bSq[k];
              if (lockedSet.has(out3Id) || out3Id === movedIn1 || out3Id === movedIn2) continue;
              const out3 = pool.get(out3Id);
              const out3Idx = out3.idx;
              const out3Club = out3.club_id;
              const fBonus3 = baseFBonus + ((step === 0 && forceSellSet.has(out3Id)) ? 50 : 0);
              const list3 = sc[out3.position];
              const lim3 = Math.min(10, list3.length);
              for (let r = 0; r < lim3; r++) {
                const in3 = list3[r];
                if (in3Sq[in3.idx]) continue;
                const nb = base.nb + out3.price_t - in3.price_t;
                if (nb < 0) continue;
                if (in3.club_id !== out3Club && cc3[in3.club_id] >= 3) continue;
                w3[k] = in3.idx;
                const la = lookaheadFast(w3, step) + fBonus3 - (st.soldEver.has(in3.fpl_id) ? 0.8 : 0);
                threeMoves.push({ base, k, out3Id, in3Id: in3.fpl_id, in3Idx: in3.idx, nb, la });
              }
              w3[k] = out3Idx;
            }
          }
          threeMoves.sort((a, b) => b.la - a.la);
          for (let m = 0; m < Math.min(6, threeMoves.length); m++) {
            const tr = threeMoves[m];
            const nsq = [...tr.base.nsq];
            nsq[tr.k] = tr.in3Id;
            const nIdx = new Int16Array(tr.base.nIdx);
            nIdx[tr.k] = tr.in3Idx;
            consider(st, nsq, nIdx, [...tr.base.moves, { outId: tr.out3Id, inId: tr.in3Id }], tr.nb);
          }
        }
      }
    }

    beam = [...nextMap.values()].sort((a, b) => b.priority - a.priority).slice(0, beamWidth);
  }

  const best = beam[0];
  if (!best) return null;
  return {
    mode: 'transfers',
    squad: best.squad,
    bankEnd: best.bank,
    totalEff: best.accNetEff,
    totalXiCap: best.accNetXiCap,
    totalTransfers: best.transfersUsed,
    totalHits: best.hitsUsed,
    weeks: best.history,
  };
}

function evaluateHoldPlan(pool, initSquad, initBankTenths, initFt, gwIndices, useBench = true) {
  let ft = initFt;
  const weeks = gwIndices.map(gi => {
    const ev = evalWeek(initSquad, gi, pool, useBench);
    const ftBefore = ft;
    ft = Math.min(5, ft + 1);
    return {
      gwIdx: gi,
      squad: [...initSquad],
      moves: [],
      hits: 0,
      hitPenalty: 0,
      ftBefore,
      ftAfter: ft,
      bankAfter: initBankTenths,
      eval: ev,
      netEff: ev.eff,
      netXiCap: ev.xiCap,
    };
  });
  return {
    mode: 'hold',
    squad: [...initSquad],
    bankEnd: initBankTenths,
    totalEff: weeks.reduce((s, w) => s + w.netEff, 0),
    totalXiCap: weeks.reduce((s, w) => s + w.netXiCap, 0),
    totalTransfers: 0,
    totalHits: 0,
    weeks,
  };
}
'''

OPTIMIZER_UI_JS = r'''
// === My Team & 1-5 Week Optimizer UI Controller ===
(function initOptimizerUI() {
  const WORKER_URL = report.meta.worker_url || "https://danielfindley-chatbot.danielfindley.workers.dev";
  const KITS = report.meta.kits || {};
  const GK_KIT = '#c6f432';
  const { pool, gws: GW_LIST } = buildPlayerPool(report);

  const state = {
    tab: 'forecast',
    horizon: Math.min(5, GW_LIST.length),
    mode: 'transfers',     // 'transfers' | 'wildcard'
    useBench: true,
    maxTotalTransfers: null, // null = Any, or integer 1..6
    maxHits: 3,            // 0 = No Hits, 3 = Allow -4
    ft: 1,
    teamMeta: null,
    loadedSnapshot: null,  // { squad, bankTenths, ft } for 1-click Reset
    baseSquad: null,       // Array of 15 fpl_ids
    bankTenths: 0,         // integer tenths of £m
    budgetTenths: 1000,    // total budget in Wildcard/FH mode
    locked: new Set(),
    forceSell: new Set(),
    plans: {},             // { best, noHit, hold }
    activePlanKey: 'hold',
    selectedStep: 0,
    inspectorTab: 'squad', // 'squad' | 'top'
    topPos: '',
    topSort: 'gw',         // 'gw' | 'horizon'
    topQuery: '',
    modalMode: 'swapOut',  // 'swapOut' (pick replacement for baseIdx) | 'bringIn' (pick outgoing slot for targetInId)
    swapTargetIdx: null,
    bringInId: null,
  };

  // --- Top Page Tabs ---
  function setTab(tab) {
    state.tab = tab;
    document.getElementById('paneForecast').hidden = tab !== 'forecast';
    document.getElementById('paneMyTeam').hidden = tab !== 'my-team';
    document.querySelectorAll('.page-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
    if (tab === 'my-team' && location.hash !== '#my-team') history.replaceState(null, '', '#my-team');
    if (tab === 'forecast' && location.hash === '#my-team') history.replaceState(null, '', '#forecast');
  }
  document.querySelectorAll('.page-tab').forEach(b => b.addEventListener('click', () => setTab(b.dataset.tab)));

  function setStatus(msg, cls = '') {
    const el = document.getElementById('optStatus');
    el.className = 'opt-status' + (cls ? ' ' + cls : '');
    el.innerHTML = msg;
  }

  function syncSeg(segId, attr, val) {
    document.querySelectorAll(`#${segId} button`).forEach(b => {
      b.classList.toggle('on', String(b.dataset[attr]) === String(val));
    });
  }

  function updateControlsVisibility() {
    const h = state.horizon;
    const isWc = state.mode === 'wildcard';
    const lbl = isWc
      ? `Build ${h}-GW Wildcard`
      : `Optimize ${h} Week${h === 1 ? '' : 's'}`;
    document.getElementById('btnOptimize').textContent = lbl;
    document.getElementById('maxTransfersGroup').hidden = isWc;
    document.getElementById('ftGroup').hidden = isWc;
    document.getElementById('hitsGroup').hidden = isWc;
    document.getElementById('budgetGroup').hidden = !isWc;

    // Show Clear Locks / Reset Squad only when relevant
    document.getElementById('btnResetConstraints').hidden = (state.locked.size === 0 && state.forceSell.size === 0);
    const modified = state.loadedSnapshot && state.baseSquad && (
      state.loadedSnapshot.bankTenths !== state.bankTenths ||
      state.loadedSnapshot.squad.some((id, idx) => id !== state.baseSquad[idx])
    );
    document.getElementById('btnResetSquad').hidden = !modified;
  }

  function shirtSvg(teamShort, isGk) {
    const k = KITS[teamShort] || ['#8b949e', '#c9d1d9', 'plain'];
    const body = isGk ? GK_KIT : k[0];
    const trim = k[1];
    const style = isGk ? 'plain' : k[2];
    const shape = 'M13 4 L4 9 L7.5 17 L11 15.5 L11 36 L29 36 L29 15.5 L32.5 17 L36 9 L27 4 Q20 9 13 4 Z';
    const stripes = style === 'stripes'
      ? [14, 20, 26].map(x => `<rect x="${x}" y="4" width="3" height="32" fill="${trim}"/>`).join('')
      : '';
    const clip = `opt-clip-${teamShort}-${isGk ? 1 : 0}-${Math.random().toString(36).slice(2, 6)}`;
    return `<svg class="fh-kit" viewBox="0 0 40 40" aria-hidden="true"><defs><clipPath id="${clip}"><path d="${shape}"/></clipPath></defs><g clip-path="url(#${clip})"><path d="${shape}" fill="${body}"/>${stripes}<path d="M13 4 L4 9 L7.5 17 L11 15.5 Z M27 4 L36 9 L32.5 17 L29 15.5 Z" fill="${style === 'plain' ? trim : body}"/></g><path d="${shape}" fill="none" stroke="rgba(0,0,0,.45)" stroke-width="1"/><path d="M15 5 Q20 10 25 5" fill="none" stroke="${trim}" stroke-width="1.6"/></svg>`;
  }

  function shortFixture(fixStr) {
    if (!fixStr || fixStr === '—') return '—';
    return fixStr.replace(/Manchester United/g, 'MUN').replace(/Manchester City/g, 'MCI')
      .replace(/Nottingham Forest/g, 'NFO').replace(/Brighton and Hove Albion/g, 'BHA')
      .replace(/Brighton & Hove Albion/g, 'BHA').replace(/Tottenham Hotspur/g, 'TOT')
      .replace(/Newcastle United/g, 'NEW').replace(/Crystal Palace/g, 'CRY')
      .replace(/Aston Villa/g, 'AVL').replace(/Leeds United/g, 'LEE')
      .replace(/Ipswich Town/g, 'IPS').replace(/Coventry City/g, 'COV')
      .replace(/Hull City/g, 'HUL').replace(/Sunderland/g, 'SUN')
      .replace(/AFC Bournemouth/g, 'BOU').replace(/Bournemouth/g, 'BOU')
      .replace(/Brentford/g, 'BRE').replace(/Liverpool/g, 'LIV')
      .replace(/Arsenal/g, 'ARS').replace(/Chelsea/g, 'CHE')
      .replace(/Everton/g, 'EVE').replace(/Fulham/g, 'FUL');
  }

  function activeGwIndices() {
    return Array.from({ length: state.horizon }, (_, i) => i);
  }

  function syncBanner() {
    const el = document.getElementById('teamBanner');
    if (!state.baseSquad) { el.hidden = true; return; }
    el.hidden = false;
    const sqVal = squadCost(state.baseSquad, pool) / 10;
    const bank = state.bankTenths / 10;
    const m = state.teamMeta;
    const leftHtml = m
      ? `<div class="team-id-left"><strong>${esc(m.team_name)}</strong><span class="team-meta">${esc(m.manager_name)}${m.overall_rank ? ` · OR <b>${Number(m.overall_rank).toLocaleString()}</b>` : ''} · GW${m.picks_gw} picks</span></div>`
      : `<div class="team-id-left"><strong>£100m Template Squad</strong><span class="team-meta">Editable starting 15</span></div>`;
    el.innerHTML = `${leftHtml}<div class="team-fin">
      <span class="fin-pill">Squad <b>£${sqVal.toFixed(1)}m</b></span>
      <label class="fin-pill" title="Click to adjust your exact bank if needed">ITB £<input id="inlineBankInput" type="number" step="0.1" min="0" max="100" value="${bank.toFixed(1)}">m</label>
      <span class="fin-pill">Total <b>£${(sqVal + bank).toFixed(1)}m</b></span>
    </div>`;
    const ib = document.getElementById('inlineBankInput');
    if (ib) {
      ib.addEventListener('change', () => {
        state.bankTenths = Math.max(0, Math.round(Number(ib.value || 0) * 10));
        state.budgetTenths = squadCost(state.baseSquad, pool) + state.bankTenths;
        document.getElementById('budgetInput').value = (state.budgetTenths / 10).toFixed(1);
        syncBanner();
        updateControlsVisibility();
      });
    }
  }

  function recomputeHoldOnly() {
    if (!state.baseSquad) return;
    const gwi = activeGwIndices();
    state.plans = {
      hold: evaluateHoldPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.useBench),
    };
    state.activePlanKey = 'hold';
    state.selectedStep = 0;
    updateControlsVisibility();
    renderWorkspace();
  }

  function runOptimize() {
    const gwi = activeGwIndices();
    state.budgetTenths = Math.max(800, Math.round(Number(document.getElementById('budgetInput').value || 100) * 10));

    if (state.mode !== 'wildcard' && !state.baseSquad) {
      setStatus('Load your FPL Team ID or click "Load £100m Template" first (or switch Mode to Wildcard / FH).', 'err');
      return;
    }

    const btn = document.getElementById('btnOptimize');
    btn.disabled = true;
    btn.textContent = 'Optimizing…';
    setStatus(`Optimizing ${state.horizon}-GW ${state.mode === 'wildcard' ? 'Wildcard / FH squad' : 'transfer plan'}…`);

    setTimeout(() => {
      try {
        const t0 = performance.now();
        if (state.mode === 'wildcard') {
          const wc = optimizeWildcard(pool, gwi, state.budgetTenths, {
            locked: state.locked,
            useBench: state.useBench,
          });
          if (!wc) {
            setStatus('Could not find a valid 15-man squad within that budget and lock constraints.', 'err');
            return;
          }
          const hold = state.baseSquad
            ? evaluateHoldPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.useBench)
            : null;
          state.plans = { best: wc, ...(hold ? { hold } : {}) };
          state.activePlanKey = 'best';
          state.selectedStep = 0;
          const ms = Math.round(performance.now() - t0);
          setStatus(`Built optimal ${state.horizon}-GW Wildcard/FH squad (£${(wc.cost / 10).toFixed(1)}m of £${(state.budgetTenths / 10).toFixed(1)}m) in ${ms}ms.`, 'ok');
          renderWorkspace();
          return;
        }

        const hold = evaluateHoldPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.useBench);
        const best = optimizeTransferPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, {
          locked: state.locked,
          forceSell: state.forceSell,
          maxTotalHits: state.maxHits,
          maxTotalTransfers: state.maxTotalTransfers,
          maxPerGw: 3,
          useBench: state.useBench,
        });
        const plans = { best, hold };
        if (best && best.totalHits > 0 && state.maxHits > 0) {
          const noHit = optimizeTransferPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, {
            locked: state.locked,
            forceSell: state.forceSell,
            maxTotalHits: 0,
            maxTotalTransfers: state.maxTotalTransfers,
            maxPerGw: 3,
            useBench: state.useBench,
          });
          if (noHit) plans.noHit = noHit;
        }
        state.plans = plans;
        state.activePlanKey = 'best';
        state.selectedStep = 0;
        const ms = Math.round(performance.now() - t0);
        const gain = best.totalEff - hold.totalEff;
        const capTxt = state.maxTotalTransfers != null ? ` (cap ${state.maxTotalTransfers})` : '';
        setStatus(
          `Optimized ${state.horizon}-GW plan${capTxt} in ${ms}ms: <b>${best.totalTransfers}</b> transfer${best.totalTransfers === 1 ? '' : 's'}, <b>${best.totalHits}</b> hit${best.totalHits === 1 ? '' : 's'} (<b>${gain >= 0 ? '+' : ''}${gain.toFixed(2)}</b> net pts vs holding).`,
          'ok'
        );
        renderWorkspace();
      } finally {
        btn.disabled = false;
        updateControlsVisibility();
      }
    }, 15);
  }

  function renderWorkspace() {
    const plan = state.plans[state.activePlanKey];
    if (!plan) {
      document.getElementById('optEmpty').hidden = false;
      document.getElementById('optWorkspace').hidden = true;
      return;
    }
    document.getElementById('optEmpty').hidden = true;
    document.getElementById('optWorkspace').hidden = false;
    syncBanner();
    updateControlsVisibility();

    const hold = state.plans.hold || plan;
    const h = plan.weeks.length;
    const gwSpan = h === 1 ? `GW${GW_LIST[plan.weeks[0].gwIdx]}` : `GW${GW_LIST[plan.weeks[0].gwIdx]}–GW${GW_LIST[plan.weeks[h - 1].gwIdx]}`;
    const diff = plan.totalEff - hold.totalEff;
    const scoreLbl = state.useBench ? 'incl. autosubs' : 'XI + Cap only';

    const kpiHtml = [
      `<div class="opt-kpi"><span>${state.plans.hold ? 'Hold Baseline' : 'Budget'}</span><strong>${state.plans.hold ? fmt(hold.totalEff) : '£' + (state.budgetTenths / 10).toFixed(1) + 'm'}</strong><small>${state.plans.hold ? `XI+C ${fmt(hold.totalXiCap)} · ${gwSpan}` : `Spent £${(plan.cost / 10).toFixed(1)}m`}</small></div>`,
      `<div class="opt-kpi gold"><span>${plan.mode === 'wildcard' ? 'Optimal Wildcard' : (state.activePlanKey === 'hold' ? 'Current Squad' : 'Optimized Plan')}</span><strong>${fmt(plan.totalEff)}</strong><small>XI+C ${fmt(plan.totalXiCap)}${plan.totalHits ? ` (after -${plan.totalHits * 4})` : ''} · ${scoreLbl}</small></div>`,
      `<div class="opt-kpi ${diff > 0.05 ? 'gain' : ''}"><span>Net Gain vs Hold</span><strong>${state.plans.hold ? ((diff >= 0 ? '+' : '') + fmt(diff)) : '—'}</strong><small>${state.plans.hold ? `${(diff / h >= 0 ? '+' : '') + (diff / h).toFixed(2)} pts/GW across ${gwSpan}` : 'Load a squad to compare'}</small></div>`,
      `<div class="opt-kpi ${plan.totalHits > 0 ? 'warn' : ''}"><span>Transfers &amp; Bank</span><strong>${plan.mode === 'wildcard' ? '15-Man' : `${plan.totalTransfers} / ${plan.totalHits} hit${plan.totalHits === 1 ? '' : 's'}`}</strong><small>End bank £${(plan.bankEnd / 10).toFixed(1)}m${state.maxTotalTransfers != null && plan.mode === 'transfers' ? ` · Max ${state.maxTotalTransfers}` : ''}</small></div>`,
    ].join('');
    document.getElementById('optKpis').innerHTML = kpiHtml;

    const planKeys = Object.keys(state.plans);
    const bar = document.getElementById('planBar');
    bar.hidden = planKeys.length <= 1;
    const labels = {
      best: state.plans.best?.mode === 'wildcard' ? 'Optimal Wildcard / FH' : `Best Plan (${state.plans.best?.totalTransfers ?? 0} moves, ${state.plans.best?.totalHits ?? 0} hits)`,
      noHit: `No-Hit Plan (${state.plans.noHit?.totalTransfers ?? 0} moves, ${fmt(state.plans.noHit?.totalEff ?? 0)} pts)`,
      hold: `Hold Current Squad (${fmt(state.plans.hold?.totalEff ?? 0)} pts)`,
    };
    document.getElementById('planChips').innerHTML = planKeys.map(k =>
      `<button type="button" class="chip ${k === state.activePlanKey ? 'on' : ''}" data-plan="${k}">${esc(labels[k] || k)}</button>`
    ).join('');

    const applyBtn = document.getElementById('btnApplyPlan');
    const gw1Moves = (state.activePlanKey !== 'hold' && plan.mode === 'transfers' && plan.weeks[0]?.moves?.length > 0);
    applyBtn.hidden = !gw1Moves;

    if (state.selectedStep >= plan.weeks.length) state.selectedStep = 0;
    document.getElementById('planTimeline').innerHTML = plan.weeks.map((wk, idx) => {
      const gwNum = GW_LIST[wk.gwIdx];
      let movesHtml = '';
      if (plan.mode === 'wildcard') {
        movesHtml = idx === 0
          ? `<div class="gw-roll">Fresh 15-man build (£${(plan.cost / 10).toFixed(1)}m)</div>`
          : `<div class="gw-roll">Hold wildcard squad</div>`;
      } else if (wk.moves.length === 0) {
        movesHtml = `<div class="gw-roll">${plan.mode === 'hold' ? 'No transfers' : `Roll FT → ${wk.ftAfter} FT${wk.ftAfter === 1 ? '' : 's'} next GW`}</div>`;
      } else {
        movesHtml = wk.moves.map((mv, mi) => {
          const outP = pool.get(mv.outId), inP = pool.get(mv.inId);
          const isHit = (mi + 1) > wk.ftBefore;
          return `<div class="gw-move"><span class="out">${esc(outP.web_name)}</span> → <span class="in">${esc(inP.web_name)}</span><span class="tag ${isHit ? 'hit' : 'ft'}">${isHit ? '-4' : 'FT'}</span></div>`;
        }).join('');
      }
      return `<button type="button" class="gw-card ${idx === state.selectedStep ? 'active' : ''}" data-step="${idx}">
        <div class="gw-card-head"><b>GW${gwNum}</b><span class="gw-card-pts">${fmt(wk.netXiCap)}<small>XI+C</small></span></div>
        <div class="gw-card-cap"><b>(C)</b> <strong>${esc(wk.eval.captain.web_name)}</strong> (${fmt(wk.eval.captain.xpts[wk.gwIdx] * 2)}) · (V) ${esc(wk.eval.vice.web_name)}</div>
        ${movesHtml}
      </button>`;
    }).join('');

    renderPitchAndInspector(plan, plan.weeks[state.selectedStep]);
  }

  function renderPitchAndInspector(plan, wk) {
    const gwNum = GW_LIST[wk.gwIdx];
    const ev = wk.eval;
    const newInSet = new Set((wk.moves || []).map(m => m.inId));

    // --- Left: Tactical Pitch ---
    document.getElementById('pitchTitle').textContent = `GW${gwNum} Starting XI · ${ev.formation}`;
    document.getElementById('pitchMeta').innerHTML = `XI+C <b>${fmt(ev.xiCap)}</b>${wk.hitPenalty ? ` (−${wk.hitPenalty} = <b>${fmt(wk.netXiCap)}</b>)` : ''} · Eff <b>${fmt(wk.netEff)}</b> · ITB <b>£${(wk.bankAfter / 10).toFixed(1)}m</b>`;

    const cardHtml = (p, isBench = false) => {
      const isCap = !isBench && p.fpl_id === ev.captain.fpl_id;
      const isVice = !isBench && p.fpl_id === ev.vice.fpl_id;
      const pts = p.xpts[wk.gwIdx] * (isCap ? 2 : 1);
      const badge = isCap ? '<span class="fh-badge">C</span>' : (isVice ? '<span class="fh-badge vice">V</span>' : '');
      const flag = (p.status === 'i' || p.status === 's' || p.status === 'u' || p.chance === 0)
        ? `<span class="fh-flag" title="${esc(p.news || 'Unavailable')}">!</span>`
        : ((p.status === 'd' || (p.chance != null && p.chance < 100)) ? `<span class="fh-flag warn" title="${esc(p.news || (p.chance + '%'))}">?</span>` : '');
      const cls = [
        'fh-p',
        newInSet.has(p.fpl_id) ? 'new-in' : '',
        state.locked.has(p.fpl_id) ? 'locked' : '',
        state.forceSell.has(p.fpl_id) ? 'forced-sell' : '',
      ].filter(Boolean).join(' ');
      return `<div class="${cls}" data-fid="${p.fpl_id}" data-fotmob="${esc(p.fotmob_id || '')}" data-gw="${gwNum}" title="${esc(p.name)} (${esc(p.team_short)}) · £${p.price.toFixed(1)}m${p.news ? ' · ' + esc(p.news) : ''}">
        <div class="fh-shirt">${shirtSvg(p.team_short, p.position === 'GK')}${badge}${flag}</div>
        <div class="fh-card-plate">
          <div class="fh-name">${esc(p.web_name)}</div>
          <div class="fh-fix">${esc(shortFixture(p.fixtures[wk.gwIdx]))}</div>
          <div class="fh-pts">${pts.toFixed(2)}</div>
        </div>
      </div>`;
    };

    const byPos = { GK: [], DEF: [], MID: [], FWD: [] };
    for (const p of ev.xi) byPos[p.position].push(p);
    document.getElementById('pitchRows').innerHTML =
      '<div class="fh-lines"><i class="fh-box-top"></i><i class="fh-half"></i><i class="fh-circle"></i><i class="fh-box-bot"></i></div>' +
      POS_ORDER.map(pos => `<div class="fh-row">${byPos[pos].map(p => cardHtml(p, false)).join('')}</div>`).join('');

    const benchSum = ev.bench.reduce((s, p) => s + p.xpts[wk.gwIdx], 0);
    document.getElementById('benchTotal').textContent = `Bench ${benchSum.toFixed(2)} (+${ev.benchAdd.toFixed(2)} autosub EV)`;
    document.getElementById('pitchBench').innerHTML = ev.bench.map(p => cardHtml(p, true)).join('');
    document.getElementById('pitchNote').innerHTML = newInSet.size
      ? `<b>Green</b> = incoming GW${gwNum} transfer · <b>Blue</b> = locked · <b>Red</b> = forced sell. Click any shirt for its simulated distribution.`
      : 'Click any shirt for its simulated points distribution. <b>Blue</b> = locked · <b>Red</b> = forced sell.';

    // --- Right: Dual-Tab Inspector (My Squad vs Top Players of Selected Week) ---
    document.getElementById('itabSquad').textContent = `My Squad (15)`;
    document.getElementById('itabTop').textContent = `Top GW${gwNum}`;
    document.querySelectorAll('#inspectorTabs .inspector-tab').forEach(b => {
      b.classList.toggle('on', b.dataset.itab === state.inspectorTab);
    });
    document.getElementById('topFilters').hidden = state.inspectorTab !== 'top';
    document.getElementById('topSortGwBtn').textContent = `GW${gwNum}`;
    document.getElementById('topSortHorBtn').textContent = `${state.horizon}-GW`;

    const sqCost = squadCost(wk.squad, pool) / 10;
    document.getElementById('squadValueMeta').innerHTML = `Value <b>£${sqCost.toFixed(1)}m</b> · Bank <b>£${(wk.bankAfter / 10).toFixed(1)}m</b>`;

    if (state.inspectorTab === 'top') {
      renderTopPlayersTable(wk);
    } else {
      renderSquadTable(wk);
    }
  }

  function renderSquadTable(wk) {
    const gwi = activeGwIndices();
    const canEdit = state.baseSquad != null && (state.activePlanKey === 'hold' || state.selectedStep === 0);
    const sqPlayers = wk.squad.map((id, idx) => ({ p: pool.get(id), idx }));
    const posRank = { GK: 0, DEF: 1, MID: 2, FWD: 3 };
    sqPlayers.sort((a, b) => (posRank[a.p.position] - posRank[b.p.position]) || (b.p.xpts[wk.gwIdx] - a.p.xpts[wk.gwIdx]));

    const gwThs = gwi.map(i => `<th class="${i === wk.gwIdx ? 'cur-gw' : ''}">GW${GW_LIST[i]}</th>`).join('');
    const rowsHtml = sqPlayers.map(({ p }) => {
      const baseIdx = state.baseSquad ? state.baseSquad.indexOf(p.fpl_id) : -1;
      const hTot = gwi.reduce((s, i) => s + p.xpts[i], 0);
      const cells = gwi.map(i => {
        const val = p.xpts[i];
        const cls = i === wk.gwIdx ? 'cur-gw' : '';
        return p.fotmob_id
          ? `<td class="${cls}"><button class="score" style="font-size:12.5px" data-player="${esc(p.fotmob_id)}" data-scope="gw:${GW_LIST[i]}">${val.toFixed(1)}</button></td>`
          : `<td class="empty ${cls}">${val.toFixed(1)}</td>`;
      }).join('');
      const lockCls = state.locked.has(p.fpl_id) ? 'lock-on' : '';
      const sellCls = state.forceSell.has(p.fpl_id) ? 'sell-on' : '';
      const actions = `<div class="act-btns">
        <button type="button" class="act-btn ${lockCls}" data-act="lock" data-fid="${p.fpl_id}" title="Lock player in squad">L</button>
        ${baseIdx >= 0 ? `<button type="button" class="act-btn ${sellCls}" data-act="sell" data-fid="${p.fpl_id}" title="Force sell in GW1">S</button>` : ''}
        ${baseIdx >= 0 && canEdit ? `<button type="button" class="act-btn" data-act="swap" data-bidx="${baseIdx}" title="Swap this player">⇄</button>` : ''}
      </div>`;
      return `<tr>
        <td><div class="p-cell"><span class="pos-tag ${p.position}">${p.position}</span><div><div class="p-name-main">${esc(p.web_name)}</div><div class="p-name-sub">${esc(p.team_short)} · £${p.price.toFixed(1)}</div></div></div></td>
        ${cells}
        <td style="color:var(--gold);font-weight:700;font-family:var(--font-mono)">${hTot.toFixed(1)}</td>
        <td>${actions}</td>
      </tr>`;
    }).join('');
    document.getElementById('squadTable').innerHTML =
      `<thead><tr><th>Player</th>${gwThs}<th>${state.horizon}GW</th><th>Actions</th></tr></thead><tbody>${rowsHtml}</tbody>`;
    document.getElementById('inspectorNote').innerHTML =
      'Click any score for its simulated distribution. Use <b>L</b> (Lock), <b>S</b> (Sell GW1), or <b>⇄</b> (Swap) — or switch to <b>Top GW' + GW_LIST[wk.gwIdx] + '</b> to browse &amp; apply top picks.';
  }

  function renderTopPlayersTable(wk) {
    const gwi = activeGwIndices();
    const gwNum = GW_LIST[wk.gwIdx];
    const ownedSet = new Set(wk.squad);
    const baseSet = new Set(state.baseSquad || []);
    const q = state.topQuery.trim().toLowerCase();

    const list = [...pool.values()]
      .filter(p => p.fotmob_id && (!state.topPos || p.position === state.topPos) && (!q || `${p.name} ${p.web_name} ${p.team} ${p.team_short}`.toLowerCase().includes(q)))
      .map(p => ({
        p,
        gwPts: p.xpts[wk.gwIdx] || 0,
        hTot: gwi.reduce((s, i) => s + (p.xpts[i] || 0), 0),
      }))
      .sort((a, b) => (state.topSort === 'gw' ? (b.gwPts - a.gwPts) || (b.hTot - a.hTot) : (b.hTot - a.hTot) || (b.gwPts - a.gwPts)))
      .slice(0, 60);

    const rowsHtml = list.map(({ p, gwPts, hTot }, idx) => {
      const inWk = ownedSet.has(p.fpl_id);
      const inBase = baseSet.has(p.fpl_id);
      const isLocked = state.locked.has(p.fpl_id);
      let actionHtml = '';
      if (inWk || inBase) {
        actionHtml = `<span class="owned-pill">In Squad</span>`;
      } else if (state.baseSquad) {
        actionHtml = `<button type="button" class="act-btn apply-btn" data-act="bring-in" data-fid="${p.fpl_id}" title="Swap into your base squad">+ Apply</button>`;
      } else {
        actionHtml = `<button type="button" class="act-btn ${isLocked ? 'lock-on' : ''}" data-act="lock" data-fid="${p.fpl_id}" title="Lock into Wildcard build">${isLocked ? 'Locked' : '+ Lock'}</button>`;
      }
      return `<tr>
        <td><div class="p-cell"><span class="rank-num">${idx + 1}</span><span class="pos-tag ${p.position}">${p.position}</span><div><div class="p-name-main">${esc(p.web_name)}</div><div class="p-name-sub">${esc(p.team_short)} · £${p.price.toFixed(1)} · ${esc(shortFixture(p.fixtures[wk.gwIdx]))}</div></div></div></td>
        <td class="${state.topSort === 'gw' ? 'cur-gw' : ''}"><button class="score" style="font-size:13px" data-player="${esc(p.fotmob_id)}" data-scope="gw:${gwNum}">${gwPts.toFixed(2)}</button></td>
        <td class="${state.topSort === 'horizon' ? 'cur-gw' : ''}" style="color:var(--gold);font-weight:700;font-family:var(--font-mono)">${hTot.toFixed(1)}</td>
        <td>${actionHtml}</td>
      </tr>`;
    }).join('') || `<tr><td colspan="4" class="no-results">No matching players</td></tr>`;

    document.getElementById('squadTable').innerHTML =
      `<thead><tr><th>Top Players · GW${gwNum}</th><th class="${state.topSort === 'gw' ? 'cur-gw' : ''}">GW${gwNum}</th><th class="${state.topSort === 'horizon' ? 'cur-gw' : ''}">${state.horizon}GW</th><th>Team</th></tr></thead><tbody>${rowsHtml}</tbody>`;
    document.getElementById('inspectorNote').innerHTML = state.baseSquad
      ? `Showing top projected players for <b>GW${gwNum}</b>. Click <b>+ Apply</b> on any player to pick which squad slot to swap them in for.`
      : `Showing top projected players for <b>GW${gwNum}</b>. Click <b>+ Lock</b> to pin a player into your Wildcard / FH squad, or load your team to swap players directly.`;
  }

  // --- Load FPL Team via Cloudflare Worker ---
  async function loadTeamById(rawId) {
    const id = String(rawId || '').trim();
    if (!/^\d{1,9}$/.test(id) || Number(id) < 1) {
      setStatus('Please enter a valid numeric FPL Team ID.', 'err');
      return;
    }
    const btn = document.getElementById('btnLoadTeam');
    btn.disabled = true;
    btn.textContent = 'Loading…';
    setStatus(`Fetching FPL Team #${id}…`);
    try {
      const res = await fetch(`${WORKER_URL}/fpl-team?id=${encodeURIComponent(id)}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status === 405) {
          throw new Error('Cloudflare Worker /fpl-team route is not deployed yet — run "wrangler deploy" in worker/.');
        }
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      const ids = (data.picks || []).map(x => Number(x.fpl_id)).filter(fid => pool.has(fid));
      if (ids.length !== 15) {
        throw new Error(`Matched ${ids.length}/15 players from Team #${id}.`);
      }
      state.teamMeta = data;
      state.baseSquad = ids;
      state.bankTenths = Math.max(0, Math.round(Number(data.bank || 0) * 10));
      state.budgetTenths = squadCost(ids, pool) + state.bankTenths;
      state.ft = Math.max(0, Math.min(5, Number(data.estimated_ft || 1)));
      state.loadedSnapshot = { squad: [...ids], bankTenths: state.bankTenths, ft: state.ft };
      state.locked.clear();
      state.forceSell.clear();

      document.getElementById('budgetInput').value = (state.budgetTenths / 10).toFixed(1);
      syncSeg('ftSeg', 'ft', state.ft);
      try { localStorage.setItem('fpl_team_id', id); } catch {}

      setStatus(`Loaded <b>${esc(data.team_name)}</b> (${esc(data.manager_name)}, GW${data.picks_gw} picks). Set your horizon &amp; transfer cap, then click <b>Optimize ${state.horizon} Weeks</b>.`, 'ok');
      recomputeHoldOnly();
    } catch (err) {
      setStatus(esc(err.message || 'Could not load team.'), 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Load Team';
    }
  }

  // --- Unified Swap / Bring-In Modal ---
  function openSwapOutModal(baseIdx) {
    state.modalMode = 'swapOut';
    state.swapTargetIdx = baseIdx;
    state.bringInId = null;
    const outP = pool.get(state.baseSquad[baseIdx]);
    const avail = state.bankTenths + outP.price_t;
    document.getElementById('swapTitle').textContent = `Replace ${outP.web_name}`;
    document.getElementById('swapSubtitle').textContent = `${outP.position} · £${outP.price.toFixed(1)}m · Max affordable £${(avail / 10).toFixed(1)}m`;
    const srch = document.getElementById('swapSearch');
    srch.hidden = false;
    srch.value = '';
    renderSwapModalList();
    document.getElementById('swapModal').showModal();
  }

  function openBringInModal(inId) {
    if (!state.baseSquad) return;
    state.modalMode = 'bringIn';
    state.bringInId = inId;
    state.swapTargetIdx = null;
    const inP = pool.get(inId);
    const gwi = activeGwIndices();
    const inH = gwi.reduce((s, i) => s + (inP.xpts[i] || 0), 0);
    document.getElementById('swapTitle').textContent = `Bring In ${inP.web_name} (${inP.team_short})`;
    document.getElementById('swapSubtitle').textContent = `${inP.position} · £${inP.price.toFixed(1)}m · ${inH.toFixed(2)} pts (${state.horizon}-GW) · Choose who to sell:`;
    document.getElementById('swapSearch').hidden = true;
    renderSwapModalList();
    document.getElementById('swapModal').showModal();
  }

  function renderSwapModalList() {
    if (!state.baseSquad) return;
    const gwi = activeGwIndices();
    const cc = clubCounts(state.baseSquad, pool);

    if (state.modalMode === 'bringIn') {
      const inP = pool.get(state.bringInId);
      const inH = gwi.reduce((s, i) => s + (inP.xpts[i] || 0), 0);
      const slots = state.baseSquad
        .map((id, bidx) => ({ bidx, p: pool.get(id) }))
        .filter(x => x.p.position === inP.position)
        .map(x => {
          const outH = gwi.reduce((s, i) => s + (x.p.xpts[i] || 0), 0);
          const nb = state.bankTenths + x.p.price_t - inP.price_t;
          const clubFull = inP.team_short !== x.p.team_short && (cc.get(inP.team_short) || 0) >= 3;
          return { ...x, outH, delta: inH - outH, nb, dis: nb < 0 || clubFull, clubFull };
        })
        .sort((a, b) => (Number(a.dis) - Number(b.dis)) || (b.delta - a.delta));

      document.getElementById('swapList').innerHTML = slots.map(({ bidx, p, outH, delta, nb, dis, clubFull }) => {
        const reason = nb < 0
          ? `Need £${(-nb / 10).toFixed(1)}m more`
          : (clubFull ? `Max 3 ${inP.team_short}` : `Bank after: £${(nb / 10).toFixed(1)}m`);
        return `<button type="button" class="swap-item" data-bidx="${bidx}" data-in="${inP.fpl_id}" ${dis ? 'disabled' : ''}>
          <div><b>Sell ${esc(p.web_name)}</b> <span class="meta">${esc(p.team_short)} · £${p.price.toFixed(1)}m · ${outH.toFixed(2)} pts · ${esc(reason)}</span></div>
          <div class="pts">${delta >= 0 ? '+' : ''}${delta.toFixed(2)}<span class="delta ${delta >= 0 ? 'pos' : 'neg'}">${state.horizon}-GW Δ</span></div>
        </button>`;
      }).join('');
      return;
    }

    const baseIdx = state.swapTargetIdx;
    if (baseIdx == null) return;
    const outP = pool.get(state.baseSquad[baseIdx]);
    const outH = gwi.reduce((s, i) => s + (outP.xpts[i] || 0), 0);
    const avail = state.bankTenths + outP.price_t;
    const sqSet = new Set(state.baseSquad);
    const q = document.getElementById('swapSearch').value.trim().toLowerCase();

    const list = [...pool.values()]
      .filter(p => p.position === outP.position && !sqSet.has(p.fpl_id) && (!q || `${p.name} ${p.web_name} ${p.team} ${p.team_short}`.toLowerCase().includes(q)))
      .map(p => ({ p, hTot: gwi.reduce((s, i) => s + p.xpts[i], 0) }))
      .sort((a, b) => (b.hTot - a.hTot) || (a.p.price_t - b.p.price_t))
      .slice(0, 60);

    document.getElementById('swapList').innerHTML = list.map(({ p, hTot }) => {
      const tooExp = p.price_t > avail;
      const clubFull = p.team_short !== outP.team_short && (cc.get(p.team_short) || 0) >= 3;
      const dis = tooExp || clubFull;
      const delta = hTot - outH;
      const reason = tooExp ? `Need £${((p.price_t - avail) / 10).toFixed(1)}m more` : (clubFull ? `Max 3 ${p.team_short}` : `Bank £${((avail - p.price_t) / 10).toFixed(1)}m`);
      return `<button type="button" class="swap-item" data-bidx="${baseIdx}" data-in="${p.fpl_id}" ${dis ? 'disabled' : ''}>
        <div><b>${esc(p.web_name)}</b> <span class="meta">${esc(p.team_short)} · £${p.price.toFixed(1)}m · ${esc(reason)}</span></div>
        <div class="pts">${hTot.toFixed(2)}<span class="delta ${delta >= 0 ? 'pos' : 'neg'}">${delta >= 0 ? '+' : ''}${delta.toFixed(2)} Δ</span></div>
      </button>`;
    }).join('') || '<div style="padding:20px;text-align:center;color:var(--ink-2)">No matching players</div>';
  }

  // --- Event Wiring ---
  document.getElementById('btnLoadTeam').addEventListener('click', () => loadTeamById(document.getElementById('fplTeamId').value));
  document.getElementById('fplTeamId').addEventListener('keydown', e => { if (e.key === 'Enter') loadTeamById(e.target.value); });

  document.getElementById('btnLoadBest').addEventListener('click', () => {
    const btn = document.getElementById('btnLoadBest');
    btn.disabled = true;
    btn.textContent = 'Building…';
    setTimeout(() => {
      try {
        const wc = optimizeWildcard(pool, [0], 1000, { useBench: state.useBench });
        if (!wc) return;
        state.teamMeta = null;
        state.baseSquad = [...wc.squad];
        state.bankTenths = 1000 - wc.cost;
        state.budgetTenths = 1000;
        state.ft = 1;
        state.loadedSnapshot = { squad: [...wc.squad], bankTenths: state.bankTenths, ft: 1 };
        state.locked.clear();
        state.forceSell.clear();
        document.getElementById('budgetInput').value = '100.0';
        syncSeg('ftSeg', 'ft', 1);
        setStatus(`Loaded optimal GW${GW_LIST[0]} £100m template. Choose your horizon &amp; total transfer limit, then click <b>Optimize ${state.horizon} Weeks</b>.`, 'ok');
        recomputeHoldOnly();
      } finally {
        btn.disabled = false;
        btn.textContent = 'Load £100m Template';
      }
    }, 15);
  });

  document.getElementById('btnResetSquad').addEventListener('click', () => {
    if (!state.loadedSnapshot) return;
    state.baseSquad = [...state.loadedSnapshot.squad];
    state.bankTenths = state.loadedSnapshot.bankTenths;
    state.ft = state.loadedSnapshot.ft;
    state.forceSell.clear();
    syncSeg('ftSeg', 'ft', state.ft);
    setStatus('Reverted squad back to your originally loaded 15.', 'ok');
    recomputeHoldOnly();
  });

  document.getElementById('btnResetConstraints').addEventListener('click', () => {
    state.locked.clear();
    state.forceSell.clear();
    updateControlsVisibility();
    if (state.plans[state.activePlanKey]) renderWorkspace();
  });

  document.getElementById('modeSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-mode]');
    if (!b) return;
    state.mode = b.dataset.mode;
    syncSeg('modeSeg', 'mode', state.mode);
    updateControlsVisibility();
  });

  document.getElementById('horizonSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-h]');
    if (!b) return;
    state.horizon = Math.min(Number(b.dataset.h), GW_LIST.length);
    syncSeg('horizonSeg', 'h', state.horizon);
    updateControlsVisibility();
    if (state.plans.best) runOptimize();
    else if (state.baseSquad) recomputeHoldOnly();
  });

  document.getElementById('maxTransfersSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-mt]');
    if (!b) return;
    state.maxTotalTransfers = b.dataset.mt === 'any' ? null : Number(b.dataset.mt);
    syncSeg('maxTransfersSeg', 'mt', b.dataset.mt);
  });

  document.getElementById('ftSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-ft]');
    if (!b) return;
    state.ft = Number(b.dataset.ft);
    syncSeg('ftSeg', 'ft', state.ft);
  });

  document.getElementById('hitsSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-hits]');
    if (!b) return;
    state.maxHits = Number(b.dataset.hits);
    syncSeg('hitsSeg', 'hits', state.maxHits);
  });

  document.getElementById('benchSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-bench]');
    if (!b) return;
    state.useBench = b.dataset.bench !== 'xi';
    syncSeg('benchSeg', 'bench', b.dataset.bench);
    if (state.plans.best) runOptimize();
    else if (state.baseSquad) recomputeHoldOnly();
  });

  document.getElementById('btnOptimize').addEventListener('click', runOptimize);

  document.getElementById('planChips').addEventListener('click', e => {
    const c = e.target.closest('button[data-plan]');
    if (!c) return;
    state.activePlanKey = c.dataset.plan;
    renderWorkspace();
  });

  document.getElementById('planTimeline').addEventListener('click', e => {
    const card = e.target.closest('.gw-card[data-step]');
    if (!card) return;
    state.selectedStep = Number(card.dataset.step);
    renderWorkspace();
  });

  document.getElementById('btnApplyPlan').addEventListener('click', () => {
    const plan = state.plans[state.activePlanKey];
    if (!plan || !plan.weeks[0]) return;
    const wk0 = plan.weeks[0];
    state.baseSquad = [...wk0.squad];
    state.bankTenths = wk0.bankAfter;
    state.ft = Math.max(0, state.ft - wk0.moves.length);
    state.forceSell.clear();
    syncSeg('ftSeg', 'ft', state.ft);
    setStatus(`Applied ${wk0.moves.length} GW${GW_LIST[0]} transfer${wk0.moves.length === 1 ? '' : 's'} to your base squad.`, 'ok');
    recomputeHoldOnly();
  });

  // Inspector tabs & Top Players filters
  document.getElementById('inspectorTabs').addEventListener('click', e => {
    const b = e.target.closest('button[data-itab]');
    if (!b) return;
    state.inspectorTab = b.dataset.itab;
    const plan = state.plans[state.activePlanKey];
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep]);
  });

  document.getElementById('topPosSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-pos]');
    if (!b) return;
    state.topPos = b.dataset.pos;
    syncSeg('topPosSeg', 'pos', state.topPos);
    const plan = state.plans[state.activePlanKey];
    if (plan) renderTopPlayersTable(plan.weeks[state.selectedStep]);
  });

  document.getElementById('topSortSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-sort]');
    if (!b) return;
    state.topSort = b.dataset.sort;
    syncSeg('topSortSeg', 'sort', state.topSort);
    const plan = state.plans[state.activePlanKey];
    if (plan) renderTopPlayersTable(plan.weeks[state.selectedStep]);
  });

  document.getElementById('topSearch').addEventListener('input', e => {
    state.topQuery = e.target.value;
    const plan = state.plans[state.activePlanKey];
    if (plan) renderTopPlayersTable(plan.weeks[state.selectedStep]);
  });

  document.getElementById('optWorkspace').addEventListener('click', e => {
    const act = e.target.closest('button[data-act]');
    if (act) {
      e.stopPropagation();
      const a = act.dataset.act;
      if (a === 'lock') {
        const fid = Number(act.dataset.fid);
        if (state.locked.has(fid)) state.locked.delete(fid);
        else { state.locked.add(fid); state.forceSell.delete(fid); }
        renderWorkspace();
      } else if (a === 'sell') {
        const fid = Number(act.dataset.fid);
        if (state.forceSell.has(fid)) state.forceSell.delete(fid);
        else { state.forceSell.add(fid); state.locked.delete(fid); }
        renderWorkspace();
      } else if (a === 'swap') {
        openSwapOutModal(Number(act.dataset.bidx));
      } else if (a === 'bring-in') {
        openBringInModal(Number(act.dataset.fid));
      }
      return;
    }
    const scBtn = e.target.closest('button.score[data-player]');
    if (scBtn) {
      openDistribution(scBtn.dataset.player, scBtn.dataset.scope);
      return;
    }
    const card = e.target.closest('.fh-p[data-fotmob]');
    if (card && card.dataset.fotmob) {
      openDistribution(card.dataset.fotmob, `gw:${card.dataset.gw}`);
    }
  });

  document.getElementById('swapSearch').addEventListener('input', renderSwapModalList);
  document.getElementById('swapList').addEventListener('click', e => {
    const btn = e.target.closest('button.swap-item[data-in]');
    if (!btn || btn.disabled) return;
    const baseIdx = Number(btn.dataset.bidx);
    const inId = Number(btn.dataset.in);
    const outP = pool.get(state.baseSquad[baseIdx]);
    const inP = pool.get(inId);
    state.baseSquad[baseIdx] = inId;
    state.bankTenths = state.bankTenths + outP.price_t - inP.price_t;
    state.forceSell.delete(outP.fpl_id);
    state.locked.delete(outP.fpl_id);
    document.getElementById('swapModal').close();
    setStatus(`Applied <b>${esc(outP.web_name)} → ${esc(inP.web_name)}</b> (Bank £${(state.bankTenths / 10).toFixed(1)}m).`, 'ok');
    recomputeHoldOnly();
  });
  document.getElementById('swapClose').addEventListener('click', () => document.getElementById('swapModal').close());
  document.getElementById('swapModal').addEventListener('click', e => { if (e.target === e.currentTarget) e.currentTarget.close(); });

  try {
    const savedId = localStorage.getItem('fpl_team_id');
    if (savedId) document.getElementById('fplTeamId').value = savedId;
  } catch {}
  updateControlsVisibility();
  if (location.hash === '#my-team') setTab('my-team');
})();
'''
