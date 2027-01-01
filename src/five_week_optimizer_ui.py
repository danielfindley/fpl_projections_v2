"""Interactive 'My Team & 1-5 Week Planner' tab assets for five-week.html.

Provides calm editorial CSS, HTML markup, and a self-contained client-side
JavaScript FPL multi-week transfer workbench with:
- True remove-first empty slots (+ Add <POS>) supporting multi-transfer budget
  pooling in any order
- Drag-and-drop swaps between Pitch/Bench and the full 691-player browser
  (including 0-xPts / bench-fodder players)
- Sortable player browser (GW xPts, Horizon xPts, Price asc/desc, Value Pts/£m)
- Per-GW transfer cancel, live weekly & total gain vs hold, and beam-search
  1-5 GW transfer / wildcard optimization.
"""
from __future__ import annotations

DEFAULT_FPL_WORKER_URL = "https://danielfindley-chatbot.danielfindley.workers.dev"

OPTIMIZER_CSS = r'''
/* === Top View Switcher === */
.page-tabs{
  display:inline-flex;justify-content:center;gap:4px;margin:20px 0 2px;
  padding:4px;background:var(--well);border:1px solid var(--border);
  border-radius:14px;flex-wrap:wrap;
}
.page-tab{
  border:1px solid transparent;background:transparent;color:var(--ink-2);
  padding:10px 22px;border-radius:10px;font:600 13.5px/1 var(--font-sans);
  cursor:pointer;display:inline-flex;align-items:center;gap:9px;
  transition:all .16s ease;
}
.page-tab:hover{color:var(--ink)}
.page-tab.active{
  background:var(--surface);border-color:var(--border);color:var(--ink);
  box-shadow:var(--shadow-sm);
}
.page-tab .pill{
  font:700 10px/1 var(--font-mono);padding:3px 7px;border-radius:999px;
  background:var(--accent-soft);color:var(--accent);letter-spacing:.03em;
}

/* === Calm Command Dock === */
.opt-panel{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-lg);
  padding:24px 28px;margin-bottom:24px;box-shadow:var(--shadow-card);
}
.opt-top{display:flex;flex-wrap:wrap;gap:12px 18px;align-items:center;justify-content:space-between}
.opt-id-wrap{display:flex;flex-wrap:wrap;gap:10px;align-items:center;flex:1 1 360px}
.opt-id-group{display:flex;gap:8px;align-items:center;flex:1 1 240px;max-width:340px}
.opt-id-group input{
  flex:1;height:42px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--well);color:var(--ink);padding:0 14px;
  font:600 13.5px var(--font-mono);outline:0;transition:border-color .15s,box-shadow .15s;
}
.opt-id-group input::placeholder{font-family:var(--font-sans);font-weight:500;color:var(--ink-3)}
.opt-id-group input:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft);background:var(--surface)}

.btn{
  height:42px;padding:0 16px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--surface);color:var(--ink);font:600 13px/1 var(--font-sans);
  cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:7px;
  white-space:nowrap;box-shadow:var(--shadow-sm);transition:all .15s ease;
}
.btn:hover{border-color:var(--accent-line);background:var(--surface-hover);color:var(--ink)}
.btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.btn-danger{color:var(--rose);border-color:rgba(190,18,60,.25)}
.btn-danger:hover{background:var(--rose-soft);border-color:var(--rose);color:var(--rose)}
.btn-link{
  border:0;background:transparent;color:var(--ink-2);font:600 12.5px/1 var(--font-sans);
  padding:8px 6px;cursor:pointer;text-decoration:underline;text-underline-offset:4px;
  text-decoration-color:var(--border-strong);transition:color .14s;
}
.btn-link:hover{color:var(--accent);text-decoration-color:var(--accent)}
.btn-accent{background:var(--ink);border-color:var(--ink);color:var(--surface);font-weight:700}
.btn-accent:hover{opacity:.88;background:var(--ink);border-color:var(--ink);color:var(--surface);transform:translateY(-1px)}
.btn-sm{height:32px;padding:0 12px;font-size:12px;border-radius:8px}
.btn-quiet{
  height:40px;padding:0 14px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--surface);color:var(--ink-2);font:600 12.5px/1 var(--font-sans);
  cursor:pointer;display:inline-flex;align-items:center;gap:7px;transition:all .14s;
}
.btn-quiet:hover{border-color:var(--accent-line);color:var(--ink);background:var(--surface-hover)}
.btn-quiet.open{border-color:var(--accent-line);background:var(--accent-soft);color:var(--accent)}
.btn-quiet .dot{width:6px;height:6px;border-radius:50%;background:var(--accent)}

/* Compact Right-Aligned Team Identity Pill */
.team-pill{
  display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;
  padding:8px 14px;border-radius:10px;background:var(--well);
  border:1px solid var(--border);font-size:12.5px;color:var(--ink-2);
}
.team-pill strong{color:var(--ink);font-size:13.5px;font-weight:700}
.team-pill b{color:var(--ink);font-family:var(--font-mono);font-weight:600}
.team-pill .sep{color:var(--ink-3)}

.opt-status{font-size:12.5px;color:var(--ink-2);margin-top:12px;line-height:1.45}
.opt-status b{color:var(--ink)}
.opt-status.err{color:var(--rose)}
.opt-status.ok{color:var(--accent)}

/* Single Calm Planner Controls Row */
.opt-controls{
  display:flex;flex-wrap:wrap;gap:14px 20px;align-items:flex-end;
  margin-top:18px;padding-top:18px;border-top:1px solid var(--border);
}
.ctl-group{display:flex;flex-direction:column;gap:7px}
.ctl-label{
  font:700 10px/1 var(--font-sans);text-transform:uppercase;
  letter-spacing:.11em;color:var(--ink-3);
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
.seg button:hover{color:var(--ink)}
.seg button:disabled{opacity:.35;cursor:not-allowed}
.seg button.on{background:var(--surface);color:var(--ink);box-shadow:var(--shadow-sm)}
.seg.mono button{font-family:var(--font-mono);font-size:12px}

/* Compact Stepper Capsule */
.stepper{
  display:inline-flex;align-items:center;height:40px;padding:3px;
  border:1px solid var(--border);border-radius:10px;background:var(--well);
}
.stepper button{
  width:32px;height:32px;border:0;border-radius:7px;background:transparent;
  color:var(--ink-2);font:700 15px/1 var(--font-mono);cursor:pointer;
  display:grid;place-items:center;transition:all .12s;
}
.stepper button:hover{background:var(--surface);color:var(--ink);box-shadow:var(--shadow-sm)}
.stepper button:disabled{opacity:.3;cursor:not-allowed}
.stepper .val{
  min-width:54px;text-align:center;font:700 13px/1 var(--font-mono);
  color:var(--ink);padding:0 6px;user-select:none;
}
.num-input{
  width:88px;height:38px;border-radius:9px;border:1px solid var(--border-strong);
  background:var(--surface);color:var(--ink);padding:0 11px;
  font:700 13px var(--font-mono);outline:0;
}
.num-input:focus{border-color:var(--accent)}

.opt-run-wrap{margin-left:auto;display:flex;gap:10px;align-items:center}
.btn-optimize{
  height:42px;padding:0 24px;font:700 13.5px/1 var(--font-sans);letter-spacing:-.01em;
  border-radius:10px;background:var(--accent);border:1px solid var(--accent);color:var(--accent-ink);
  box-shadow:0 6px 18px var(--accent-soft);cursor:pointer;transition:all .15s ease;
}
.btn-optimize:hover{background:var(--accent-hover);border-color:var(--accent-hover);color:var(--accent-ink);transform:translateY(-1px)}
.btn-optimize:disabled{opacity:.55;transform:none;cursor:not-allowed}

/* Collapsible Advanced Options Drawer */
.opt-drawer{
  display:flex;flex-wrap:wrap;gap:16px 24px;align-items:flex-end;
  margin-top:16px;padding:16px 18px;border-radius:12px;
  background:var(--well);border:1px solid var(--border);
}

/* Active Lock & Ban Rules Bar */
.rules-bar{
  display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center;
  margin-top:16px;padding-top:14px;border-top:1px solid var(--border);
}
.rules-bar .rules-lbl{
  font:700 10px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.11em;
  color:var(--ink-3);margin-right:2px;
}
.rule-pill{
  display:inline-flex;align-items:center;gap:6px;padding:4px 6px 4px 10px;
  border-radius:999px;font:600 12px/1 var(--font-sans);border:1px solid transparent;
}
.rule-pill.lock{background:var(--sky-soft);border-color:rgba(2,132,199,.32);color:var(--sky)}
.rule-pill.ban{background:var(--rose-soft);border-color:rgba(190,18,60,.3);color:var(--rose)}
.rule-pill b{font-weight:700}
.rule-scope{
  border:0;background:rgba(255,255,255,.55);color:inherit;border-radius:999px;
  padding:3px 6px;font:700 10.5px/1 var(--font-mono);cursor:pointer;outline:0;
}
[data-theme="dark"] .rule-scope{background:rgba(0,0,0,.28)}
.rule-scope option{background:var(--surface);color:var(--ink)}
.rule-x{
  border:0;background:transparent;color:inherit;width:19px;height:19px;border-radius:999px;
  font:700 13px/1 var(--font-sans);cursor:pointer;display:grid;place-items:center;opacity:.75;
}
.rule-x:hover{opacity:1;background:rgba(0,0,0,.1)}
.rules-actions{margin-left:auto;display:inline-flex;align-items:center;gap:8px}

/* === Calm Summary Strip & 3-Card Hero Strip === */
.hold-strip{
  display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px 24px;
  padding:16px 24px;margin-bottom:22px;border-radius:14px;
  background:var(--surface);border:1px solid var(--border);box-shadow:var(--shadow-card);
}
.hold-strip .hs-main{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.hold-strip .hs-label{font:700 10.5px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.1em;color:var(--ink-3)}
.hold-strip .hs-val{font:700 24px/1 var(--font-mono);color:var(--gold)}
.hold-strip .hs-sub{font-size:13px;color:var(--ink-2)}

.opt-kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:20px}
.opt-kpi{
  background:var(--surface);border:1px solid var(--border);border-radius:14px;
  padding:20px 24px;box-shadow:var(--shadow-card);
}
.opt-kpi span{display:block;font:700 10.5px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.1em;color:var(--ink-3)}
.opt-kpi strong{
  display:block;font:700 28px/1.15 var(--font-mono);color:var(--ink);
  margin-top:8px;letter-spacing:-.02em;font-variant-numeric:tabular-nums;
}
.opt-kpi small{display:block;font-size:12.5px;color:var(--ink-2);margin-top:5px}
.opt-kpi.gain{border-color:var(--accent-line);background:linear-gradient(180deg,var(--accent-soft),var(--surface) 72%)}
.opt-kpi.gain strong{color:var(--accent)}
.opt-kpi.loss{border-color:rgba(190,18,60,.28);background:linear-gradient(180deg,var(--rose-soft),var(--surface) 72%)}
.opt-kpi.loss strong{color:var(--rose)}
.opt-kpi.gold strong{color:var(--gold)}

/* === Plan Switcher + Active Transfers Bar === */
.plan-bar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px 14px;margin-bottom:16px}
.plan-chips{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.chip{
  border:1px solid var(--border-strong);background:var(--surface);color:var(--ink-2);
  padding:8px 14px;border-radius:999px;font:600 12px/1 var(--font-sans);cursor:pointer;
  transition:all .14s ease;
}
.chip:hover{color:var(--ink);border-color:var(--accent-line)}
.chip.on{background:var(--accent-soft);border-color:var(--accent-line);color:var(--accent)}

/* === Week Timeline with Weekly Gain & Inline Transfer Cancel === */
.timeline{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin-bottom:24px}
.gw-card{
  background:var(--surface);border:1px solid var(--border);border-radius:14px;
  padding:16px 18px;cursor:pointer;text-align:left;position:relative;overflow:hidden;
  transition:border-color .16s,transform .16s,background .16s;box-shadow:var(--shadow-card);
}
.gw-card:hover{border-color:var(--border-strong);transform:translateY(-1px)}
.gw-card.active{border-color:var(--accent-line);background:linear-gradient(180deg,var(--accent-soft),var(--surface) 60%)}
.gw-card.active::before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:var(--accent)}
.gw-card.is-wc{border-color:rgba(15,110,67,.42)}
.gw-card.is-fh{border-color:rgba(180,83,9,.45)}
.chip-badge{
  display:inline-flex;align-items:center;gap:4px;padding:2.5px 7px;border-radius:999px;
  font:800 9.5px/1 var(--font-mono);letter-spacing:.04em;text-transform:uppercase;
}
.chip-badge.wc{background:var(--accent-soft);color:var(--accent);border:1px solid var(--accent-line)}
.chip-badge.fh{background:var(--gold-bg);color:var(--gold);border:1px solid rgba(180,83,9,.32)}
.kept-badge{
  display:inline-flex;align-items:center;padding:2px 6px;border-radius:5px;
  font:700 9px/1 var(--font-mono);letter-spacing:.05em;text-transform:uppercase;
  color:var(--ink-3);background:var(--well);border:1px solid var(--border);margin-left:6px;vertical-align:middle;
}
.gw-card-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:7px}
.gw-card-head b{font:800 14px/1 var(--font-sans);color:var(--ink)}
.gw-card-score{display:inline-flex;align-items:baseline;gap:6px}
.gw-card-pts{font:700 18px/1 var(--font-mono);color:var(--gold);font-variant-numeric:tabular-nums}
.wk-delta{
  font:700 11px/1 var(--font-mono);padding:2.5px 6px;border-radius:5px;
  font-variant-numeric:tabular-nums;
}
.wk-delta.pos{background:var(--accent-soft);color:var(--accent)}
.wk-delta.neg{background:var(--rose-soft);color:var(--rose)}
.gw-card-cap{font-size:12px;color:var(--ink-2);margin-bottom:8px}
.gw-card-cap strong{color:var(--ink);font-weight:700}
.gw-move{
  font-size:12px;padding:5px 6px 5px 8px;border-radius:7px;background:var(--well);
  border:1px solid var(--border);margin-top:5px;line-height:1.35;
  display:flex;align-items:center;gap:5px;
}
.gw-move.pending{border-style:dashed;border-color:var(--gold);background:var(--gold-bg)}
.gw-move-txt{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.gw-move .out{color:var(--rose);font-weight:600}
.gw-move .in{color:var(--accent);font-weight:700}
.gw-move .open-lbl{color:var(--gold);font-weight:700}
.gw-move .tag{padding:2px 5px;border-radius:4px;font:700 9.5px/1 var(--font-mono);flex-shrink:0}
.gw-move .tag.ft{background:var(--accent-soft);color:var(--accent)}
.gw-move .tag.hit{background:var(--rose-soft);color:var(--rose)}
.gw-move-x{
  border:0;background:transparent;color:var(--ink-3);width:20px;height:20px;
  border-radius:5px;font:700 14px/1 var(--font-sans);cursor:pointer;flex-shrink:0;
  display:grid;place-items:center;transition:all .12s;
}
.gw-move-x:hover{background:var(--rose-soft);color:var(--rose)}
.gw-roll{font-size:12px;color:var(--ink-3);margin-top:4px}
.gw-rules{display:flex;flex-wrap:wrap;gap:4px;margin-top:7px}
.gw-rule-tag{
  display:inline-flex;align-items:center;gap:3px;padding:2px 6px;border-radius:5px;
  font:700 10px/1.1 var(--font-sans);max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.gw-rule-tag.lock{background:var(--sky-soft);color:var(--sky)}
.gw-rule-tag.ban{background:var(--rose-soft);color:var(--rose)}

/* === Studio Workspace: Pitch (Left) + All-Players / Squad Inspector (Right) === */
.pitch-layout{display:grid;grid-template-columns:minmax(0,1.10fr) minmax(0,1.02fr);gap:24px;align-items:start}
.pitch-box,.squad-panel{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-lg);
  padding:24px 26px;box-shadow:var(--shadow-card);
}
.pitch-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:18px;flex-wrap:wrap}
.pitch-head h3{font:700 20px/1.15 var(--font-display);letter-spacing:-.015em;color:var(--ink)}
.pitch-meta{font-size:12.5px;color:var(--ink-2)}
.pitch-meta b{color:var(--gold);font-family:var(--font-mono)}
.pitch-meta .pm-gain{color:var(--accent);font-weight:700;font-family:var(--font-mono)}
.pitch-meta .pm-loss{color:var(--rose);font-weight:700;font-family:var(--font-mono)}

/* Stadium Pitch + Empty Open-Slot Cards */
.fh-pitch{
  position:relative;border-radius:14px;padding:24px 12px 26px;
  background:
    radial-gradient(ellipse 90% 55% at 50% 8%,rgba(255,255,255,.10),transparent 65%),
    repeating-linear-gradient(180deg,var(--pitch-1) 0,var(--pitch-1) 48px,var(--pitch-2) 48px,var(--pitch-2) 96px);
  border:1px solid var(--pitch-border);
  box-shadow:inset 0 0 36px rgba(0,0,0,.22);
  overflow:hidden;display:flex;flex-direction:column;gap:20px;
}
.fh-lines{position:absolute;inset:12px;border:1px solid rgba(255,255,255,.22);border-radius:6px;pointer-events:none}
.fh-half{position:absolute;left:0;right:0;top:50%;border-top:1px solid rgba(255,255,255,.22)}
.fh-circle{position:absolute;left:50%;top:50%;width:82px;height:82px;margin:-41px 0 0 -41px;border:1px solid rgba(255,255,255,.22);border-radius:50%}
.fh-box-top{position:absolute;left:50%;top:0;width:44%;height:14%;transform:translateX(-50%);border:1px solid rgba(255,255,255,.20);border-top:0;border-radius:0 0 4px 4px}
.fh-box-bot{position:absolute;left:50%;bottom:0;width:44%;height:14%;transform:translateX(-50%);border:1px solid rgba(255,255,255,.20);border-bottom:0;border-radius:4px 4px 0 0}
.fh-row{position:relative;z-index:1;display:flex;justify-content:space-evenly;gap:6px;flex-wrap:nowrap}
.fh-p{
  width:112px;max-width:21%;text-align:center;cursor:pointer;position:relative;
  padding:6px 4px;border-radius:10px;
  transition:transform .14s ease,background .14s ease,opacity .16s ease,box-shadow .16s ease;
}
.fh-p[draggable="true"]{cursor:grab}
.fh-p[draggable="true"]:active{cursor:grabbing}
.fh-p:hover{background:rgba(255,255,255,.14);transform:translateY(-2px)}
.fh-p.locked{box-shadow:inset 0 0 0 2px #38bdf8;background:rgba(56,189,248,.22)}
.fh-p.banned{box-shadow:inset 0 0 0 2px #fb7185;background:rgba(251,113,133,.24)}
.fh-p.new-in{box-shadow:inset 0 0 0 2px #86efac;background:rgba(134,239,172,.22)}
.fh-rule-badge{
  position:absolute;left:-5px;bottom:-3px;width:18px;height:18px;border-radius:999px;
  display:grid;place-items:center;box-shadow:0 2px 6px rgba(0,0,0,.35);
}
.fh-rule-badge.lock{background:#0284c7;color:#fff}
.fh-rule-badge.ban{background:#e11d48;color:#fff}

/* Empty Removed Slot Card (+ Add <POS>) */
.fh-p.empty-slot{
  border:2px dashed rgba(255,255,255,.65);
  background:rgba(15,23,20,.26);
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  min-height:94px;gap:4px;
}
.fh-p.empty-slot:hover{border-color:#fff;background:rgba(255,255,255,.18)}
.fh-p.empty-slot.focused{
  border-color:#fde047;background:rgba(253,224,71,.22);
  box-shadow:0 0 0 3px rgba(253,224,71,.35);
}
.fh-bench .fh-p.empty-slot{
  border-color:var(--border-strong);background:var(--surface);color:var(--ink);
}
.fh-bench .fh-p.empty-slot .empty-plus{color:var(--accent)}
.fh-bench .fh-p.empty-slot .empty-lbl{color:var(--ink)}
.fh-bench .fh-p.empty-slot .empty-sub{color:var(--ink-2)}
.empty-plus{font:700 22px/1 var(--font-mono);color:#fff}
.empty-lbl{font:800 11px/1.1 var(--font-sans);color:#fff;letter-spacing:.03em}
.empty-sub{font:600 9.5px/1.2 var(--font-sans);color:rgba(255,255,255,.8);max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:0 4px}

/* Hover action buttons on Pitch/Bench cards */
.fh-x{
  position:absolute;right:2px;top:2px;z-index:3;width:20px;height:20px;border-radius:999px;
  border:0;background:rgba(20,26,22,.82);color:#fff;font:700 12px/1 var(--font-sans);
  display:grid;place-items:center;cursor:pointer;opacity:0;transition:opacity .14s,background .14s;
  box-shadow:0 2px 6px rgba(0,0,0,.35);
}
.fh-p:hover .fh-x,.fh-p.empty-slot .fh-x{opacity:1}
.fh-x:hover{background:#e11d48}
.fh-x.undo{left:2px;right:auto;background:#0f6e43;font-size:11px}
.fh-x.undo:hover{background:#e11d48}

/* Active Drag-and-Drop States */
.fh-p.drop-dim{opacity:.35;transform:none}
.fh-p.drop-valid{
  box-shadow:0 0 0 2px #4ade80,0 0 18px rgba(74,222,128,.45);
  background:rgba(74,222,128,.22);
}
.fh-p.drop-invalid{
  box-shadow:0 0 0 1.5px #fb7185;background:rgba(251,113,133,.18);opacity:.65;
}
.fh-p.drop-over{
  transform:scale(1.06)!important;
  box-shadow:0 0 0 3px #ffffff,0 0 22px rgba(74,222,128,.75)!important;
  background:rgba(74,222,128,.36)!important;
}
.drop-hint{
  position:absolute;left:50%;bottom:calc(100% + 2px);transform:translateX(-50%);
  background:#141a16;color:#fff;font:700 10px/1 var(--font-mono);white-space:nowrap;
  padding:3px 6px;border-radius:5px;pointer-events:none;box-shadow:0 3px 10px rgba(0,0,0,.35);
}
.drop-hint.bad{background:#be123c}

.fh-shirt{position:relative;width:44px;height:44px;margin:0 auto 5px}
.fh-kit{width:44px;height:44px;display:block;filter:drop-shadow(0 4px 6px rgba(0,0,0,.35))}
.fh-badge{
  position:absolute;right:-6px;top:-4px;min-width:19px;height:19px;border-radius:999px;
  background:#f59e0b;color:#141a16;font:800 10px/1 var(--font-sans);
  display:grid;place-items:center;padding:0 4px;box-shadow:0 2px 6px rgba(0,0,0,.35);
}
.fh-badge.vice{background:#e2e8f0;color:#141a16}
.fh-flag{
  position:absolute;left:-5px;top:-4px;width:17px;height:17px;border-radius:999px;
  background:#e11d48;color:#fff;font:800 10px/1 var(--font-sans);display:grid;place-items:center;
}
.fh-flag.warn{background:#f59e0b;color:#141a16}
.fh-card-plate{
  border-radius:7px;overflow:hidden;border:1px solid rgba(20,28,23,.12);
  background:var(--plate-bg);backdrop-filter:blur(6px);
  box-shadow:0 3px 10px rgba(0,0,0,.22);
}
.fh-name{
  font:700 11.5px/1.2 var(--font-sans);color:var(--plate-ink);padding:3px 5px 1px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.fh-fix{
  font:500 9.5px/1.2 var(--font-sans);color:var(--plate-sub);padding:0 5px 2px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.fh-pts{
  font:700 11.5px/1.25 var(--font-mono);color:var(--plate-pts-ink);
  background:var(--plate-pts-bg);padding:2px 5px;font-variant-numeric:tabular-nums;
}

.fh-bench-label{
  font:700 10.5px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.1em;
  color:var(--ink-3);margin:20px 2px 10px;display:flex;justify-content:space-between;align-items:center;
}
.fh-bench{
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;
  background:var(--well);border:1px solid var(--border);border-radius:12px;padding:12px 10px;
}
.fh-bench .fh-p{width:auto;max-width:none}

/* === Right Inspector: My Squad / All Players (691) === */
.inspector-head{
  display:flex;justify-content:space-between;align-items:center;gap:12px;
  margin-bottom:14px;flex-wrap:wrap;
}
.inspector-tabs{
  display:inline-flex;padding:3px;border-radius:10px;background:var(--well);
  border:1px solid var(--border);gap:2px;
}
.inspector-tab{
  border:0;background:transparent;color:var(--ink-2);padding:9px 15px;
  border-radius:7px;font:700 13px/1 var(--font-sans);cursor:pointer;
  transition:all .14s ease;white-space:nowrap;
}
.inspector-tab:hover{color:var(--ink)}
.inspector-tab.on{background:var(--surface);color:var(--ink);box-shadow:var(--shadow-sm)}

/* Active Open-Slot Focus Banner */
.slot-banner{
  display:flex;justify-content:space-between;align-items:center;gap:10px;
  padding:9px 13px;border-radius:10px;margin-bottom:12px;
  background:var(--accent-soft);border:1px solid var(--accent-line);
  font-size:12.5px;color:var(--accent);font-weight:600;
}
.slot-banner button{
  border:0;background:transparent;color:var(--accent);font:700 11.5px var(--font-sans);
  cursor:pointer;text-decoration:underline;
}

.top-filters{display:flex;flex-direction:column;gap:8px;margin-bottom:12px}
.top-filter-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.top-search{
  flex:1 1 150px;height:34px;border-radius:8px;border:1px solid var(--border-strong);
  background:var(--surface);color:var(--ink);padding:0 11px;font:500 12.5px var(--font-sans);outline:0;
}
.top-search:focus{border-color:var(--accent)}
.mini-seg{display:inline-flex;padding:2px;border-radius:8px;background:var(--well);border:1px solid var(--border);gap:1px}
.mini-seg button{
  border:0;background:transparent;color:var(--ink-2);padding:0 9px;height:28px;
  border-radius:6px;font:700 11px/1 var(--font-sans);cursor:pointer;white-space:nowrap;
}
.mini-seg button:hover{color:var(--ink)}
.mini-seg button.on{background:var(--surface);color:var(--ink);box-shadow:var(--shadow-sm)}
.toggle-pill{
  height:32px;padding:0 11px;border-radius:8px;border:1px solid var(--border-strong);
  background:var(--surface);color:var(--ink-2);font:700 11px/1 var(--font-sans);
  cursor:pointer;white-space:nowrap;transition:all .14s;
}
.toggle-pill:hover{color:var(--ink);border-color:var(--accent-line)}
.toggle-pill.on{background:var(--accent-soft);border-color:var(--accent-line);color:var(--accent)}

.squad-table-wrap{
  overflow-y:auto;overflow-x:auto;max-height:600px;border:1px solid var(--border);
  border-radius:12px;background:var(--surface);
}
.squad-tbl{width:100%;min-width:0;border-collapse:collapse;font-size:12.5px}
.squad-tbl th{
  position:sticky;top:0;z-index:2;background:var(--surface-2);color:var(--ink-3);
  font:700 10px/1 var(--font-sans);text-transform:uppercase;letter-spacing:.07em;
  padding:11px 8px;border-bottom:1px solid var(--border-strong);text-align:right;
  white-space:nowrap;
}
.squad-tbl th:first-child{text-align:left;padding-left:12px}
.squad-tbl th:last-child{padding-right:12px}
.squad-tbl th.cur-gw{color:var(--accent)}
.squad-tbl th button.th-sort{
  all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:3px;
}
.squad-tbl th button.th-sort:hover{color:var(--ink)}
.squad-tbl td{
  padding:10px 8px;border-bottom:1px solid var(--border);text-align:right;
  font-variant-numeric:tabular-nums;vertical-align:middle;white-space:nowrap;
}
.squad-tbl td:first-child{text-align:left;padding-left:12px;white-space:normal}
.squad-tbl td:last-child{padding-right:12px}
.squad-tbl tbody tr:last-child td{border-bottom:0}
.squad-tbl tbody tr:hover td{background:var(--surface-hover)}
.squad-tbl tbody tr.is-owned td{background:var(--accent-soft)}
.squad-tbl tbody tr.is-owned td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
.squad-tbl tbody tr.is-owned:hover td{background:rgba(15,110,67,.15)}
.squad-tbl tbody tr.is-locked td{background:var(--sky-soft)}
.squad-tbl tbody tr.is-locked td:first-child{box-shadow:inset 3px 0 0 var(--sky)}
.squad-tbl tbody tr.is-banned td{background:var(--rose-soft)}
.squad-tbl tbody tr.is-banned td:first-child{box-shadow:inset 3px 0 0 var(--rose)}
.squad-tbl tbody tr.is-banned .p-name-main{text-decoration:line-through;opacity:.72}
.squad-tbl tbody tr[draggable="true"]{cursor:grab}
.squad-tbl tbody tr[draggable="true"]:active{cursor:grabbing}
.squad-tbl tbody tr.drop-valid td{background:var(--accent-soft)}
.squad-tbl tbody tr.drop-over td{background:rgba(15,110,67,.22);outline:1px solid var(--accent)}
.squad-tbl tbody tr.drop-dim{opacity:.4}
.squad-tbl tbody tr.open-row td{background:var(--gold-bg)}
.squad-tbl .p-cell{display:flex;align-items:center;gap:8px;min-width:0}
.p-cell>div{min-width:0}
.drag-grip{color:var(--ink-3);font-size:13px;letter-spacing:-2px;user-select:none;opacity:.65}
.squad-tbl tbody tr:hover .drag-grip{opacity:1;color:var(--accent)}
.p-name-main{font-weight:700;color:var(--ink);font-size:13px;line-height:1.25;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:155px}
.p-name-sub{font-size:11px;color:var(--ink-3);margin-top:1px;font-family:var(--font-mono);white-space:nowrap}
.price-col{font-family:var(--font-mono);color:var(--ink-2);font-weight:600;font-size:12px}
.price-sub{display:block;font:500 9.5px/1.2 var(--font-mono);color:var(--ink-3);margin-top:2px;white-space:nowrap}
.pos-tag{
  display:inline-grid;place-items:center;width:30px;height:20px;border-radius:5px;
  font:700 9.5px/1 var(--font-mono);flex-shrink:0;
}
.pos-tag.GK{background:var(--pos-gk-bg);color:var(--pos-gk-ink)}
.pos-tag.DEF{background:var(--pos-def-bg);color:var(--pos-def-ink)}
.pos-tag.MID{background:var(--pos-mid-bg);color:var(--pos-mid-ink)}
.pos-tag.FWD{background:var(--pos-fwd-bg);color:var(--pos-fwd-ink)}

.act-btns{display:inline-flex;gap:4px;align-items:center;justify-content:flex-end;opacity:.78;transition:opacity .14s}
.squad-tbl tbody tr:hover .act-btns,.act-btns.has-active{opacity:1}
.act-btn{
  border:1px solid var(--border-strong);background:var(--surface);color:var(--ink-2);
  border-radius:6px;padding:4px 7px;font:700 10.5px/1 var(--font-sans);cursor:pointer;
  transition:all .12s ease;display:inline-flex;align-items:center;justify-content:center;
}
.act-btn.icon-btn{width:25px;height:25px;padding:0}
.act-btn:hover{color:var(--ink);border-color:var(--accent-line);background:var(--surface-hover)}
.act-btn.lock-on{background:var(--sky-soft);border-color:var(--sky);color:var(--sky)}
.act-btn.lock-other{border-color:rgba(2,132,199,.45);color:var(--sky);opacity:.85}
.act-btn.ban-on,.act-btn.sell-on{background:var(--rose-soft);border-color:var(--rose);color:var(--rose)}
.act-btn.ban-other{border-color:rgba(190,18,60,.4);color:var(--rose);opacity:.85}
.act-btn.apply-btn{
  background:var(--accent-soft);border-color:var(--accent-line);color:var(--accent);
  padding:5px 9px;font-size:11px;
}
.act-btn.apply-btn:hover{background:var(--accent);color:var(--accent-ink);border-color:var(--accent)}
.act-btn.apply-btn:disabled{opacity:.38;cursor:not-allowed;background:var(--well);border-color:var(--border);color:var(--ink-3)}
.owned-pill{
  display:inline-block;padding:4px 8px;border-radius:999px;
  background:var(--well);color:var(--ink-2);font:700 10px/1 var(--font-sans);
}
.show-more-btn{
  width:100%;border:0;border-top:1px solid var(--border);background:var(--surface-2);
  color:var(--accent);padding:11px;font:700 12px/1 var(--font-sans);cursor:pointer;
}
.show-more-btn:hover{background:var(--accent-soft)}

/* === Add/Swap Dialog === */
#swapModal{width:min(540px,calc(100% - 28px))}
.swap-search{
  width:100%;height:40px;border-radius:10px;border:1px solid var(--border-strong);
  background:var(--well);color:var(--ink);padding:0 14px;
  font:500 13.5px var(--font-sans);margin-bottom:12px;outline:0;
}
.swap-search:focus{border-color:var(--accent);background:var(--surface)}
.swap-list{max-height:380px;overflow:auto;border:1px solid var(--border);border-radius:12px;background:var(--surface)}
.swap-item{
  display:flex;justify-content:space-between;align-items:center;gap:12px;width:100%;
  border:0;border-bottom:1px solid var(--border);background:transparent;color:var(--ink);
  padding:12px 15px;cursor:pointer;text-align:left;font:inherit;font-size:13px;
  transition:background .12s;
}
.swap-item:last-child{border-bottom:0}
.swap-item:hover{background:var(--accent-soft)}
.swap-item:disabled{opacity:.4;cursor:not-allowed}
.swap-item .meta{display:block;font-size:11.5px;color:var(--ink-2);margin-top:2px}
.swap-item .pts{font:700 14px var(--font-mono);color:var(--gold);white-space:nowrap;text-align:right}
.swap-item .delta{display:block;font:700 11px var(--font-mono);margin-top:2px}
.swap-item .delta.pos{color:var(--accent)}
.swap-item .delta.neg{color:var(--rose)}

.opt-empty{
  text-align:center;padding:56px 28px;background:var(--surface);
  border:1px dashed var(--border-strong);border-radius:var(--radius-lg);color:var(--ink-2);
}
.opt-empty h3{font:700 20px/1.2 var(--font-display);color:var(--ink);margin-bottom:8px}
.opt-empty p{max-width:500px;margin:0 auto;font-size:14px;line-height:1.6}
.opt-note{font-size:12px;color:var(--ink-3);margin-top:14px;line-height:1.55}
.opt-note b{color:var(--ink-2)}

@media(max-width:1060px){.pitch-layout{grid-template-columns:1fr}}
@media(max-width:740px){
  .opt-panel{padding:18px 16px}
  .pitch-box,.squad-panel{padding:18px 16px}
  .opt-kpis{grid-template-columns:1fr}
  .opt-kpi strong{font-size:24px}
  .opt-run-wrap{margin-left:0;width:100%}
  .btn-optimize{flex:1}
  .fh-p{width:84px}
  .fh-name,.fh-pts{font-size:10px}
}
'''

OPTIMIZER_HTML = r'''
  <section class="view-pane" id="paneMyTeam" hidden>
    <div class="opt-panel">
      <div class="opt-top">
        <div class="opt-id-wrap">
          <div class="opt-id-group">
            <input id="fplTeamId" type="text" inputmode="numeric" pattern="[0-9]*" placeholder="FPL Team ID (e.g. 684393)" aria-label="FPL Team ID">
            <button class="btn btn-accent" id="btnLoadTeam" type="button">Load Team</button>
          </div>
          <button class="btn-link" id="btnLoadBest" type="button">or try £100m template</button>
        </div>
        <div class="team-pill" id="teamBanner" hidden></div>
      </div>

      <div class="opt-status" id="optStatus">Enter your FPL Team ID to load your 15-man squad, or try the £100m template.</div>

      <div class="opt-controls">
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

        <div class="ctl-group">
          <span class="ctl-label">Chip</span>
          <div class="seg" id="modeSeg" role="group" aria-label="Planner chip mode">
            <button type="button" data-mode="transfers" class="on" title="Standard transfer plan using FTs">Transfers</button>
            <button type="button" data-mode="wildcard" title="Permanent 15-man rebuild + transfers before/after">Wildcard</button>
            <button type="button" data-mode="freehit" title="1-week temporary squad that reverts next GW">Free Hit</button>
          </div>
        </div>

        <div class="ctl-group" id="chipWeekGroup" hidden>
          <span class="ctl-label" id="chipWeekLabel">FH Week</span>
          <div class="seg mono" id="chipWeekSeg" role="group" aria-label="Chip gameweek"></div>
        </div>

        <div class="ctl-group" id="rollBiasGroup">
          <span class="ctl-label" title="Higher bias values banked Free Transfers against injuries, suspensions, and surprises">Roll Bias</span>
          <div class="seg" id="rollBiasSeg" role="group" aria-label="Roll transfer bias">
            <button type="button" data-rb="0" class="on" title="Pure max xPts — spend FTs freely">Off</button>
            <button type="button" data-rb="0.35" title="Light FT protection — skip marginal churn">Low</button>
            <button type="button" data-rb="0.65" title="Balanced — bank FTs against surprises">Med</button>
            <button type="button" data-rb="1" title="Patient — roll aggressively toward 4–5 FTs">High</button>
          </div>
        </div>

        <div class="ctl-group" id="ftGroup">
          <span class="ctl-label">Free Transfers</span>
          <div class="stepper" id="ftStepper">
            <button type="button" id="ftMinus" aria-label="Decrease free transfers">−</button>
            <span class="val" id="ftVal">1 FT</span>
            <button type="button" id="ftPlus" aria-label="Increase free transfers">+</button>
          </div>
        </div>

        <div class="ctl-group" id="budgetGroup" hidden>
          <label class="ctl-label" for="budgetInput" id="budgetLabel">Budget (£m)</label>
          <input class="num-input" id="budgetInput" type="number" step="0.1" min="80" max="130" value="100.0">
        </div>

        <div class="opt-run-wrap">
          <button class="btn-quiet" id="btnOptions" type="button" aria-expanded="false">
            <span>Options</span>
            <span class="dot" id="optDot" hidden></span>
          </button>
          <button class="btn-optimize" id="btnOptimize" type="button">Optimize 5 Weeks</button>
        </div>
      </div>

      <div class="opt-drawer" id="optDrawer" hidden>
        <div class="ctl-group" id="startGwGroup">
          <span class="ctl-label" title="Skip earlier gameweeks entirely (to keep GW19 moves and optimize from GW20, click the GW20 card below instead)">Window Start</span>
          <div class="seg mono" id="startGwSeg" role="group" aria-label="Starting gameweek"></div>
        </div>

        <div class="ctl-group" id="hitsGroup">
          <span class="ctl-label">Hits (-4 pts)</span>
          <div class="seg" id="hitsSeg" role="group" aria-label="Allow point hits">
            <button type="button" data-hits="0">No Hits</button>
            <button type="button" data-hits="3" class="on">Allow -4</button>
          </div>
        </div>

        <div class="ctl-group">
          <span class="ctl-label">Bench Scoring</span>
          <div class="seg" id="benchSeg" role="group" aria-label="Bench autosub scoring">
            <button type="button" data-bench="autosub" class="on">+ Autosubs</button>
            <button type="button" data-bench="xi">XI Only</button>
          </div>
        </div>

        <div class="ctl-group" id="bankGroup">
          <label class="ctl-label" for="bankInput">Bank ITB (£m)</label>
          <input class="num-input" id="bankInput" type="number" step="0.1" min="0" max="100" value="0.0">
        </div>

        <div class="ctl-group" id="drawerBudgetGroup" hidden>
          <label class="ctl-label" for="drawerBudgetInput" id="drawerBudgetLabel">Chip Budget (£m)</label>
          <input class="num-input" id="drawerBudgetInput" type="number" step="0.1" min="80" max="130" value="100.0">
        </div>

        <div class="ctl-group" style="flex-direction:row;gap:8px;align-items:center;margin-left:auto">
          <button class="btn btn-sm" id="btnResetConstraints" type="button" hidden>Clear Locks &amp; Bans</button>
        </div>
      </div>

      <div class="rules-bar" id="constraintsBar" hidden></div>
    </div>

    <div id="optEmpty" class="opt-empty">
      <h3>Load Your Squad to Start Planning</h3>
      <p>Enter your numeric FPL Team ID above to pull your 15-man squad, bank, and free transfers &mdash; remove players to free budget, drag &amp; drop replacements from all 691 players, or hit <strong>Optimize</strong>.</p>
    </div>

    <div id="optWorkspace" hidden>
      <div class="hold-strip" id="holdStrip" hidden></div>
      <div class="opt-kpis" id="optKpis" hidden></div>

      <div class="plan-bar" id="planBar" hidden>
        <div class="plan-chips" id="planChips"></div>
        <div class="plan-chips">
          <button class="btn btn-sm btn-danger" id="btnCancelAll" type="button" hidden>Cancel All Transfers</button>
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
              <button type="button" class="inspector-tab on" data-itab="squad" id="itabSquad">My Squad</button>
              <button type="button" class="inspector-tab" data-itab="top" id="itabTop">All Players</button>
            </div>
            <span class="team-meta" id="squadValueMeta"></span>
          </div>

          <div class="slot-banner" id="slotBanner" hidden></div>

          <div class="top-filters" id="topFilters" hidden>
            <div class="top-filter-row">
              <div class="mini-seg" id="topPosSeg">
                <button type="button" data-pos="" class="on">All</button>
                <button type="button" data-pos="GK">GK</button>
                <button type="button" data-pos="DEF">DEF</button>
                <button type="button" data-pos="MID">MID</button>
                <button type="button" data-pos="FWD">FWD</button>
              </div>
              <button type="button" class="toggle-pill" id="btnAffordable">Affordable</button>
            </div>
            <div class="top-filter-row">
              <input class="top-search" id="topSearch" type="search" placeholder="Search any player or club…">
              <div class="mini-seg" id="topSortSeg">
                <button type="button" data-sort="gw" class="on" id="topSortGwBtn">GW ↓</button>
                <button type="button" data-sort="horizon" id="topSortHorBtn">5W</button>
                <button type="button" data-sort="price" id="topSortPriceBtn">£</button>
                <button type="button" data-sort="value" id="topSortValBtn">Pts/£</button>
              </div>
            </div>
          </div>

          <div class="squad-table-wrap">
            <table class="squad-tbl" id="squadTable"></table>
            <button type="button" class="show-more-btn" id="btnShowAllPlayers" hidden></button>
          </div>
          <div class="opt-note" id="inspectorNote"></div>
        </div>
      </div>
    </div>
  </section>

<dialog id="swapModal">
  <div class="modal-head">
    <div><h2 id="swapTitle">Transfer Player</h2><p id="swapSubtitle"></p></div>
    <button class="close" id="swapClose" aria-label="Close">×</button>
  </div>
  <div class="modal-body">
    <input class="swap-search" id="swapSearch" type="search" placeholder="Search player or club…">
    <div class="swap-list" id="swapList"></div>
  </div>
</dialog>
'''

# Pure solver + multi-week transfer ledger module (shared by browser UI and Node unit tests!)
OPTIMIZER_SOLVER_JS = r'''
const FORMATIONS = [[3,4,3],[3,5,2],[4,3,3],[4,4,2],[4,5,1],[5,3,2],[5,4,1]];
const AUTOSUB_W = { vice: 0.0322, gk2: 0.0194, b1: 0.2603, b2: 0.0751, b3: 0.0165 };
const FT_BUFFER_CURVE = [0, 0, 1.0, 1.75, 2.30, 2.70];
const POS_QUOTA = { GK: 2, DEF: 5, MID: 5, FWD: 3 };
const POS_ORDER = ['GK', 'DEF', 'MID', 'FWD'];

function buildPlayerPool(reportObj) {
  const gwsList = reportObj.meta.gameweeks;
  const nGws = gwsList.length;
  const pool = new Map();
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

  const xptsByGw = Array.from({ length: nGws }, () => new Float64Array(nextSlot));
  const posByIdx = new Uint8Array(nextSlot);
  const priceByIdx = new Int16Array(nextSlot);
  const clubByIdx = new Uint8Array(nextSlot);
  const fplToIdx = new Map();
  const minPriceByPos = { GK: 999, DEF: 999, MID: 999, FWD: 999 };
  for (const p of pool.values()) {
    fplToIdx.set(p.fpl_id, p.idx);
    posByIdx[p.idx] = p.pos_code;
    priceByIdx[p.idx] = p.price_t;
    clubByIdx[p.idx] = p.club_id;
    if (p.price_t < minPriceByPos[p.position]) minPriceByPos[p.position] = p.price_t;
    for (let g = 0; g < nGws; g++) xptsByGw[g][p.idx] = p.xpts[g];
  }
  pool._fast = { xptsByGw, posByIdx, priceByIdx, clubByIdx, fplToIdx, nClubs: nextClubId, minPriceByPos };
  return { pool, fotmobToFpl, gws: gwsList };
}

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

  let c1_1f = g0, c2_1f = -1e9;
  if (d0 > c1_1f) { c2_1f = c1_1f; c1_1f = d0; } else if (d0 > c2_1f) { c2_1f = d0; }
  if (d1 > c1_1f) { c2_1f = c1_1f; c1_1f = d1; } else if (d1 > c2_1f) { c2_1f = d1; }
  if (m0 > c1_1f) { c2_1f = c1_1f; c1_1f = m0; } else if (m0 > c2_1f) { c2_1f = m0; }
  if (m1 > c1_1f) { c2_1f = c1_1f; c1_1f = m1; } else if (m1 > c2_1f) { c2_1f = m1; }
  if (f0 > c1_1f) { c2_1f = c1_1f; c1_1f = f0; } else if (f0 > c2_1f) { c2_1f = f0; }

  let c1_2f = c1_1f, c2_2f = c2_1f;
  if (f1 > c1_2f) { c2_2f = c1_2f; c1_2f = f1; } else if (f1 > c2_2f) { c2_2f = f1; }

  const g1Add = useBench ? 0.0194 * g1 : 0;
  const v2fAdd = useBench ? (c1_2f + 0.0322 * c2_2f + g1Add) : c1_2f;
  const v1fAdd = useBench ? (c1_1f + 0.0322 * c2_1f + g1Add) : c1_1f;

  let best = -1e9, eff;
  eff = g0 + dSum3 + mSum4 + fSum3 + v2fAdd;
  if (useBench) { _b[0] = d3; _b[1] = d4; _b[2] = m4; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  eff = g0 + dSum3 + mSum5 + fSum2 + v2fAdd;
  if (useBench) { _b[0] = d3; _b[1] = d4; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  eff = g0 + dSum4 + mSum3 + fSum3 + v2fAdd;
  if (useBench) { _b[0] = d4; _b[1] = m3; _b[2] = m4; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  eff = g0 + dSum4 + mSum4 + fSum2 + v2fAdd;
  if (useBench) { _b[0] = d4; _b[1] = m4; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  eff = g0 + dSum4 + mSum5 + f0 + v1fAdd;
  if (useBench) { _b[0] = d4; _b[1] = f1; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
  eff = g0 + dSum5 + mSum3 + fSum2 + v2fAdd;
  if (useBench) { _b[0] = m3; _b[1] = m4; _b[2] = f2; _sortDesc3(_b); eff += 0.2603 * _b[0] + 0.0751 * _b[1] + 0.0165 * _b[2]; }
  if (eff > best) best = eff;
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

// Handles both full 15-man squads AND partial squads while players are temporarily removed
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

  const gk1 = byPos.GK[0] || null;
  const gk2 = byPos.GK[1] || null;

  const scoreLineup = (xi, benchOut, formationLabel) => {
    const sortedXi = [...xi].sort(cmp);
    const cap = sortedXi[0] || null;
    const vice = sortedXi[1] || cap;
    let xiSum = 0;
    for (let i = 0; i < xi.length; i++) xiSum += xi[i].xpts[gwIdx];
    const capPts = cap ? cap.xpts[gwIdx] : 0;
    const vicePts = vice && vice !== cap ? vice.xpts[gwIdx] : 0;
    const xiCap = xiSum + capPts;
    const b1 = benchOut[0] ? benchOut[0].xpts[gwIdx] : 0;
    const b2 = benchOut[1] ? benchOut[1].xpts[gwIdx] : 0;
    const b3 = benchOut[2] ? benchOut[2].xpts[gwIdx] : 0;
    const g2 = gk2 ? gk2.xpts[gwIdx] : 0;
    const benchAdd = AUTOSUB_W.vice * vicePts + AUTOSUB_W.gk2 * g2 + AUTOSUB_W.b1 * b1 + AUTOSUB_W.b2 * b2 + AUTOSUB_W.b3 * b3;
    const eff = useBench ? (xiCap + benchAdd) : xiCap;
    return {
      eff,
      xiCap,
      benchAdd,
      formation: formationLabel,
      xi,
      bench: [gk2, ...benchOut].filter(Boolean),
      captain: cap,
      vice,
    };
  };

  let best = null;
  for (let fi = 0; fi < FORMATIONS.length; fi++) {
    const [nD, nM, nF] = FORMATIONS[fi];
    if (byPos.DEF.length < nD || byPos.MID.length < nM || byPos.FWD.length < nF) continue;
    const xi = [];
    if (gk1) xi.push(gk1);
    for (let i = 0; i < nD; i++) xi.push(byPos.DEF[i]);
    for (let i = 0; i < nM; i++) xi.push(byPos.MID[i]);
    for (let i = 0; i < nF; i++) xi.push(byPos.FWD[i]);
    const benchOut = [];
    for (let i = nD; i < byPos.DEF.length; i++) benchOut.push(byPos.DEF[i]);
    for (let i = nM; i < byPos.MID.length; i++) benchOut.push(byPos.MID[i]);
    for (let i = nF; i < byPos.FWD.length; i++) benchOut.push(byPos.FWD[i]);
    benchOut.sort(cmp);
    const cand = scoreLineup(xi, benchOut, `${nD}-${nM}-${nF}`);
    if (!best || cand.eff > best.eff + 1e-9) best = cand;
  }

  // Graceful fallback if user temporarily removed players so no standard formation fits
  if (!best) {
    const outAll = [...byPos.DEF, ...byPos.MID, ...byPos.FWD].sort(cmp);
    const xiOut = outAll.slice(0, 10);
    const benchOut = outAll.slice(10);
    const xi = gk1 ? [gk1, ...xiOut] : xiOut;
    const nD = xiOut.filter(p => p.position === 'DEF').length;
    const nM = xiOut.filter(p => p.position === 'MID').length;
    const nF = xiOut.filter(p => p.position === 'FWD').length;
    best = scoreLineup(xi, benchOut, `${nD}-${nM}-${nF}`);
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
    const p = pool.get(squadIds[i]);
    if (p) m.set(p.team_short, (m.get(p.team_short) || 0) + 1);
  }
  return m;
}

function normalizeSellPrices(raw) {
  if (!raw) return null;
  const m = new Map();
  if (typeof raw.get === 'function' && typeof raw.entries === 'function') {
    for (const [k, v] of raw.entries()) {
      if (v != null && Number.isFinite(Number(v))) m.set(Number(k), Math.round(Number(v)));
    }
    return m.size ? m : null;
  }
  for (const [k, v] of Object.entries(raw)) {
    if (v != null && Number.isFinite(Number(v))) m.set(Number(k), Math.round(Number(v)));
  }
  return m.size ? m : null;
}

function sellPriceOf(pool, id, sellPrices, soldOrig) {
  if (sellPrices && sellPrices.has(id) && (!soldOrig || !soldOrig.has(id))) {
    return sellPrices.get(id);
  }
  const p = pool.get(id);
  return p ? p.price_t : 0;
}

function squadCost(squadIds, pool, sellPrices = null, soldOrig = null) {
  let s = 0;
  for (let i = 0; i < squadIds.length; i++) {
    s += sellPriceOf(pool, squadIds[i], sellPrices, soldOrig);
  }
  return s;
}

function canonicalKey(squadIds) {
  return [...squadIds].sort((a, b) => a - b).join(',');
}

// === Multi-Week Interactive Transfer Ledger (with Remove-First Open Slots, Batch Pooling, Real FPL Selling Prices & WC/FH Chips) ===
function evaluateTransferLedger(pool, initSquad, initBankTenths, initFt, gwIndices, movesByStep, useBench = true, hitCost = 4, pendingOutByStep = null, rawSellPrices = null, chipConfig = null) {
  const sellPrices = normalizeSellPrices(rawSellPrices);
  let curSq = [...initSquad];
  let curBank = initBankTenths;
  let curFt = initFt;
  const soldOrig = new Set();
  let totalTransfers = 0;
  let totalHits = 0;
  let droppedDownstream = 0;
  const cleanMovesByStep = [];
  const cleanPendingByStep = [];
  const weeks = [];

  for (let s = 0; s < gwIndices.length; s++) {
    const gi = gwIndices[s];

    // Active Chip week (Wildcard = permanent rebuild; Free Hit = 1-week squad that reverts next GW)
    if (chipConfig && s === chipConfig.step && Array.isArray(chipConfig.squad) && chipConfig.squad.length === 15) {
      const chipSq = [...chipConfig.squad];
      const enteringSoldOrig = new Set(soldOrig);
      const enteringSquad = [...curSq];
      const enteringSellMap = _filterSellMap(sellPrices, enteringSquad, enteringSoldOrig);
      const chipBudget = chipConfig.customBudget != null
        ? chipConfig.customBudget
        : (squadCost(enteringSquad, pool, enteringSellMap) + curBank);
      const chipCost = squadCost(chipSq, pool, enteringSellMap);
      const chipBank = Math.max(0, chipBudget - chipCost);
      const ev = evalWeek(chipSq, gi, pool, useBench);
      const ftBefore = curFt;
      // 2024/25+ FPL rules: both Wildcard & Free Hit preserve banked FTs without gaining +1
      const ftAfter = Math.max(1, Math.min(5, curFt));
      cleanMovesByStep.push([]);
      cleanPendingByStep.push([]);

      if (chipConfig.type === 'freehit') {
        weeks.push({
          gwIdx: gi,
          squad: chipSq,
          soldOrig: new Set(soldOrig),
          enteringSquad,
          enteringSoldOrig,
          chip: 'freehit',
          chipCost,
          chipBudget,
          revertsTo: [...curSq],
          openSlots: [],
          moves: [],
          hits: 0,
          hitPenalty: 0,
          ftBefore,
          ftAfter,
          bankAfter: chipBank,
          eval: ev,
          netEff: ev.eff,
          netXiCap: ev.xiCap,
        });
        // Free Hit reverts curSq, curBank, soldOrig immediately after this GW; FTs preserved
        curFt = ftAfter;
        continue;
      }

      if (chipConfig.type === 'wildcard') {
        const chipSet = new Set(chipSq);
        for (const origId of initSquad) {
          if (!chipSet.has(origId)) soldOrig.add(origId);
        }
        weeks.push({
          gwIdx: gi,
          squad: chipSq,
          soldOrig: new Set(soldOrig),
          enteringSquad,
          enteringSoldOrig,
          chip: 'wildcard',
          chipCost,
          chipBudget,
          openSlots: [],
          moves: [],
          hits: 0,
          hitPenalty: 0,
          ftBefore,
          ftAfter,
          bankAfter: chipBank,
          eval: ev,
          netEff: ev.eff,
          netXiCap: ev.xiCap,
        });
        curSq = chipSq;
        curBank = chipBank;
        curFt = ftAfter;
        continue;
      }
    }

    const raw = (movesByStep && movesByStep[s]) ? movesByStep[s] : [];
    const rawPending = (pendingOutByStep && pendingOutByStep[s]) ? pendingOutByStep[s] : [];

    // Collapse same-GW chains (A->B then B->C => A->C; A->B then B->A => cancel)
    const collapsed = [];
    for (const mv of raw) {
      if (!mv || mv.outId === mv.inId) continue;
      const prevIdx = collapsed.findIndex(x => x.inId === mv.outId);
      if (prevIdx >= 0) {
        if (collapsed[prevIdx].outId === mv.inId) {
          collapsed.splice(prevIdx, 1);
        } else {
          collapsed[prevIdx] = { outId: collapsed[prevIdx].outId, inId: mv.inId };
        }
      } else {
        collapsed.push({ outId: mv.outId, inId: mv.inId });
      }
    }

    // Try applying the whole GW batch together first so paired moves work in any order
    // (e.g., bringing in Palmer before finishing selling Haaland in the same GW!)
    const tryBatch = (list, pendList) => {
      const sq = [...curSq];
      let bank = curBank;
      for (const mv of list) {
        const idx = sq.indexOf(mv.outId);
        if (idx < 0 || sq.includes(mv.inId)) return null;
        const outP = pool.get(mv.outId), inP = pool.get(mv.inId);
        if (!outP || !inP || outP.position !== inP.position) return null;
        const outSell = sellPriceOf(pool, mv.outId, sellPrices, soldOrig);
        sq[idx] = mv.inId;
        bank += outSell - inP.price_t;
      }
      // Also account for open pending removals in this GW
      const validPend = [];
      for (const pid of pendList) {
        const idx = sq.indexOf(pid);
        if (idx >= 0) {
          const outSell = sellPriceOf(pool, pid, sellPrices, soldOrig);
          sq.splice(idx, 1);
          bank += outSell;
          validPend.push(pid);
        }
      }
      if (bank < 0) return null;
      const cc = clubCounts(sq, pool);
      for (const c of cc.values()) if (c > 3) return null;
      return { sq, bank, applied: list.map(m => ({ ...m })), validPend };
    };

    let res = tryBatch(collapsed, rawPending);
    if (!res) {
      // Fallback: apply individually if an earlier-GW cancel invalidated a specific move
      const sq = [...curSq];
      let bank = curBank;
      const applied = [];
      for (const mv of collapsed) {
        const idx = sq.indexOf(mv.outId);
        if (idx < 0 || sq.includes(mv.inId)) { droppedDownstream++; continue; }
        const outP = pool.get(mv.outId), inP = pool.get(mv.inId);
        if (!outP || !inP || outP.position !== inP.position) { droppedDownstream++; continue; }
        const outSell = sellPriceOf(pool, mv.outId, sellPrices, soldOrig);
        const nb = bank + outSell - inP.price_t;
        if (nb < 0) { droppedDownstream++; continue; }
        const cc = clubCounts(sq, pool);
        if (inP.team_short !== outP.team_short && (cc.get(inP.team_short) || 0) >= 3) { droppedDownstream++; continue; }
        sq[idx] = mv.inId;
        bank = nb;
        applied.push({ outId: mv.outId, inId: mv.inId });
      }
      const validPend = [];
      for (const pid of rawPending) {
        const idx = sq.indexOf(pid);
        if (idx >= 0) {
          const outSell = sellPriceOf(pool, pid, sellPrices, soldOrig);
          sq.splice(idx, 1);
          bank += outSell;
          validPend.push(pid);
        }
      }
      res = { sq, bank, applied, validPend };
    }

    const openSlots = res.validPend.map(outId => {
      const p = pool.get(outId);
      const sellT = sellPriceOf(pool, outId, sellPrices, soldOrig);
      return { outId, position: p.position, price_t: sellT, now_t: p.price_t, web_name: p.web_name };
    });

    // Any originally-owned player sold (or removed) in this step loses locked profit if ever re-bought later
    for (const mv of res.applied) soldOrig.add(mv.outId);
    for (const pid of res.validPend) soldOrig.add(pid);

    const k = res.applied.length;
    const hits = Math.max(0, k - curFt);
    const hitPen = hits * hitCost;
    const ftBefore = curFt;
    const ftAfter = Math.min(5, Math.max(0, curFt - k) + 1);
    const ev = evalWeek(res.sq, gi, pool, useBench);

    cleanMovesByStep.push(res.applied);
    cleanPendingByStep.push(res.validPend);
    weeks.push({
      gwIdx: gi,
      squad: [...res.sq],
      soldOrig: new Set(soldOrig),
      openSlots,
      moves: res.applied,
      hits,
      hitPenalty: hitPen,
      ftBefore,
      ftAfter,
      bankAfter: res.bank,
      eval: ev,
      netEff: ev.eff - hitPen,
      netXiCap: ev.xiCap - hitPen,
    });

    // Note: if step had pending open slots, keep those slots removed downstream until filled
    curSq = res.sq;
    curBank = res.bank;
    curFt = ftAfter;
    totalTransfers += k;
    totalHits += hits;
  }

  const totalOpen = cleanPendingByStep.reduce((s, a) => s + a.length, 0);
  const mode = chipConfig ? chipConfig.type : ((totalTransfers > 0 || totalOpen > 0) ? 'transfers' : 'hold');
  const chipWk = chipConfig ? weeks[chipConfig.step] : null;
  const resolvedChip = chipConfig ? {
    ...chipConfig,
    cost: chipWk && chipWk.chipCost != null ? chipWk.chipCost : chipConfig.cost,
    budget: chipWk && chipWk.chipBudget != null ? chipWk.chipBudget : chipConfig.budget,
  } : null;
  return {
    mode,
    chip: resolvedChip,
    squad: curSq,
    bankEnd: curBank,
    ftEnd: curFt,
    soldOrigEnd: new Set(soldOrig),
    totalEff: weeks.reduce((s, w) => s + w.netEff, 0),
    totalXiCap: weeks.reduce((s, w) => s + w.netXiCap, 0),
    totalTransfers,
    totalHits,
    totalOpen,
    weeks,
    cleanMovesByStep,
    cleanPendingByStep,
    droppedDownstream,
  };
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
  const sellPrices = normalizeSellPrices(opts.sellPrices);
  const effPrice = (p) => (sellPrices && sellPrices.has(p.fpl_id) ? sellPrices.get(p.fpl_id) : p.price_t);
  const useBench = opts.useBench !== false;
  const fast = pool._fast;
  const nSlots = fast.posByIdx.length;
  // Ensure existing owned players with locked profit value stay eligible in Wildcard candidates
  const keepOwned = new Set(lockedSet);
  if (sellPrices) for (const id of sellPrices.keys()) if (!excludedSet.has(id)) keepOwned.add(id);
  const cands = buildCandidatesByPos(pool, gwIndices, keepOwned, excludedSet);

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

    for (const id of lockedSet) {
      if (!tryAdd(pool.get(id))) return null;
    }
    if (seedPlayerId != null) tryAdd(pool.get(seedPlayerId));

    for (const pos of POS_ORDER) {
      const cheap = [...cands[pos]].sort((a, b) => (effPrice(a) - effPrice(b)) || (hSumMap.get(b.fpl_id) - hSumMap.get(a.fpl_id)));
      for (const p of cheap) {
        if (posCnt[pos] >= POS_QUOTA[pos]) break;
        tryAdd(p);
      }
    }
    if (sq.length !== 15) return null;
    let curCost = squadCost(sq, pool, sellPrices);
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
        const outPr = effPrice(outP);
        const posList = cands[outP.position];
        for (let j = 0; j < posList.length; j++) {
          const inP = posList[j];
          if (inSq[inP.idx]) continue;
          const dc = effPrice(inP) - outPr;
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
      curCost += effPrice(p);
    }
    let curScore = evalHorizonFast(sqIdx, gwIndices, fast, useBench);

    const shortCands = {};
    for (const pos of POS_ORDER) {
      const top = cands[pos].slice(0, pos === 'GK' ? 7 : 12);
      const cheap = [...cands[pos]].sort((a, b) => (effPrice(a) - effPrice(b)) || (hSumMap.get(b.fpl_id) - hSumMap.get(a.fpl_id))).slice(0, 4);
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
          const outPr = effPrice(outP);
          const posList = cands[outP.position];
          for (let j = 0; j < posList.length; j++) {
            const inP = posList[j];
            if (inSq[inP.idx]) continue;
            const newCost = curCost - outPr + effPrice(inP);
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
        const out1Pr = effPrice(out1);
        const list1 = shortCands[out1.position];
        for (let j = i + 1; j < 15; j++) {
          const out2Id = sq[j];
          if (lockedSet.has(out2Id)) continue;
          const out2 = pool.get(out2Id);
          const out2Idx = out2.idx;
          const out2Club = out2.club_id;
          const out2Pr = effPrice(out2);
          const list2 = shortCands[out2.position];
          const baseRem = budgetTenths - (curCost - out1Pr - out2Pr);
          for (let a = 0; a < list1.length; a++) {
            const in1 = list1[a];
            if (inSq[in1.idx]) continue;
            const in1Pr = effPrice(in1);
            if (in1Pr > baseRem - 38) continue;
            const t1 = in1.club_id;
            const c1Base = cc[t1] - (out1Club === t1 ? 1 : 0) - (out2Club === t1 ? 1 : 0) + 1;
            if (c1Base > 3) continue;
            sqIdx[i] = in1.idx;
            for (let b = 0; b < list2.length; b++) {
              const in2 = list2[b];
              if (in2.idx === in1.idx || inSq[in2.idx]) continue;
              const pairCost = in1Pr + effPrice(in2);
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
                best2 = { i, j, out1, out2, in1, in2, newCost: curCost - out1Pr - out2Pr + pairCost };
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
      openSlots: [],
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
    totalOpen: 0,
    weeks,
  };
}

function optimizeTransferPlan(pool, initSquad, initBankTenths, initFt, gwIndices, opts = {}) {
  const H = gwIndices.length;
  const lockByStep = Array.from({ length: H }, (_, s) => new Set(opts.lockByStep && opts.lockByStep[s] ? opts.lockByStep[s] : []));
  const banByStep = Array.from({ length: H }, (_, s) => new Set(opts.banByStep && opts.banByStep[s] ? opts.banByStep[s] : []));
  // Backward-compatible flat options: locked (all steps), forceSell (step 0), excluded (all steps)
  if (opts.locked) {
    for (const id of opts.locked) {
      for (let s = 0; s < H; s++) lockByStep[s].add(id);
    }
  }
  if (opts.forceSell) {
    for (const id of opts.forceSell) if (H > 0) banByStep[0].add(id);
  }
  if (opts.excluded) {
    for (const id of opts.excluded) {
      for (let s = 0; s < H; s++) banByStep[s].add(id);
    }
  }
  // If same player appears in both lock and ban for the same step, lock takes precedence
  for (let s = 0; s < H; s++) {
    for (const id of lockByStep[s]) banByStep[s].delete(id);
  }

  const allLockedIds = new Set();
  const anyBanIds = new Set();
  let hasAnyConstraints = false;
  for (let s = 0; s < H; s++) {
    if (lockByStep[s].size > 0 || banByStep[s].size > 0) hasAnyConstraints = true;
    for (const id of lockByStep[s]) allLockedIds.add(id);
    for (const id of banByStep[s]) anyBanIds.add(id);
  }
  // Only drop a player globally from candidate pool if banned in EVERY step
  const alwaysBannedIds = new Set();
  for (const id of anyBanIds) {
    if (H > 0 && banByStep.every(st => st.has(id))) alwaysBannedIds.add(id);
  }
  const hasFutureConstraints = Array.from({ length: H }, (_, s) => {
    for (let f = s + 1; f < H; f++) {
      if (lockByStep[f].size > 0 || banByStep[f].size > 0) return true;
    }
    return false;
  });
  const hasFutureLocks = Array.from({ length: H }, (_, s) => {
    for (let f = s + 1; f < H; f++) {
      if (lockByStep[f].size > 0) return true;
    }
    return false;
  });

  const sellPrices = normalizeSellPrices(opts.sellPrices);
  const useBench = opts.useBench !== false;
  const maxTotalHits = Number(opts.maxTotalHits ?? 3);
  const maxTotalTransfers = opts.maxTotalTransfers == null ? null : Number(opts.maxTotalTransfers);
  const rollBias = Math.max(0, Math.min(1, Number(opts.rollBias ?? 0)));
  const maxPerGw = Number(opts.maxPerGw ?? 3);
  const hitCost = Number(opts.hitCost ?? 4);
  const beamWidth = Math.max(Number(opts.beamWidth ?? 16), hasAnyConstraints ? 24 : 16);
  const fast = pool._fast;
  const nSlots = fast.posByIdx.length;
  const VIOL_PEN = 200;

  const cands = buildCandidatesByPos(pool, gwIndices, allLockedIds, alwaysBannedIds);
  // Concave option value for rolling FTs into future weeks + exiting the horizon with banked FTs
  const stepFlexW = rollBias * 0.45;
  const termFlexW = rollBias * 3.2;

  function futureFlexEst(ftNext, step) {
    if (rollBias <= 0) return 0;
    let f = ftNext, s = 0;
    for (let k = step + 1; k < H; k++) {
      const fAfter = Math.min(5, f + 1);
      s += (k < H - 1 ? stepFlexW : termFlexW) * FT_BUFFER_CURVE[fAfter];
      f = fAfter;
    }
    return s;
  }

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

  // Admissible feasibility check: penalize states that physically cannot satisfy upcoming locks/bans
  function futureInfeasibilityPen(sq, bank, ftNext, hitsUsedNext, totalUsed, step, soldEver) {
    if (!hasFutureConstraints[step]) return 0;
    const sqSet = new Set(sq);
    let pen = 0;
    for (let f = step + 1; f < H; f++) {
      const fLocks = lockByStep[f];
      const fBans = banByStep[f];
      if (fLocks.size === 0 && fBans.size === 0) continue;
      const missingLocks = [];
      for (const id of fLocks) if (!sqSet.has(id)) missingLocks.push(pool.get(id));
      let presentBans = 0;
      for (const id of fBans) if (sqSet.has(id)) presentBans++;
      if (missingLocks.length === 0 && presentBans === 0) continue;

      // Optimistic funding-move lower bound for missing locks at step f
      let extraFundMoves = 0;
      let clubExcessMoves = 0;
      if (missingLocks.length > 0) {
        const usedAsOut = new Set();
        let cashNeed = 0;
        const missByPos = { GK: [], DEF: [], MID: [], FWD: [] };
        const missByClub = new Map();
        for (const mp of missingLocks) {
          if (!mp) continue;
          missByPos[mp.position].push(mp);
          missByClub.set(mp.club_id, (missByClub.get(mp.club_id) || 0) + 1);
        }
        for (const pos of POS_ORDER) {
          const needArr = missByPos[pos];
          if (!needArr.length) continue;
          const availOut = sq
            .map(id => pool.get(id))
            .filter(p => p && p.position === pos && !fLocks.has(p.fpl_id))
            .sort((a, b) => sellPriceOf(pool, b.fpl_id, sellPrices, soldEver) - sellPriceOf(pool, a.fpl_id, sellPrices, soldEver));
          for (let i = 0; i < needArr.length; i++) {
            cashNeed += needArr[i].price_t;
            if (availOut[i]) {
              cashNeed -= sellPriceOf(pool, availOut[i].fpl_id, sellPrices, soldEver);
              usedAsOut.add(availOut[i].fpl_id);
            }
          }
        }
        let cashGap = cashNeed - bank;
        if (cashGap > 0) {
          const freeables = [];
          for (const id of sq) {
            if (fLocks.has(id) || usedAsOut.has(id)) continue;
            const p = pool.get(id);
            if (!p) continue;
            const fr = sellPriceOf(pool, id, sellPrices, soldEver) - (fast.minPriceByPos[p.position] || 38);
            if (fr > 0) freeables.push(fr);
          }
          freeables.sort((a, b) => b - a);
          for (let i = 0; i < freeables.length && cashGap > 0; i++) {
            cashGap -= freeables[i];
            extraFundMoves++;
          }
          if (cashGap > 0) pen += VIOL_PEN;
        }
        // Club cap lower bound
        for (const [cid, addCnt] of missByClub.entries()) {
          let ownedInClub = 0;
          let samePosOwned = 0;
          for (const id of sq) {
            const p = pool.get(id);
            if (p && p.club_id === cid) {
              ownedInClub++;
              if (!fLocks.has(id) && missByPos[p.position].length > 0) samePosOwned++;
            }
          }
          const excess = (ownedInClub + addCnt - Math.min(addCnt, samePosOwned)) - 3;
          if (excess > 0) clubExcessMoves += excess;
        }
      }

      const minMoves = Math.max(missingLocks.length + Math.max(extraFundMoves, clubExcessMoves), presentBans);
      const stepsLeft = f - step;
      const capPerGw = maxPerGw * stepsLeft;
      const capHits = (ftNext + Math.max(0, stepsLeft - 1)) + Math.max(0, maxTotalHits - hitsUsedNext);
      const capTot = maxTotalTransfers == null ? 99 : Math.max(0, maxTotalTransfers - totalUsed);
      const maxPoss = Math.min(capPerGw, capHits, capTot);
      if (minMoves > maxPoss) {
        pen += VIOL_PEN * (minMoves - maxPoss);
      }
    }
    return pen;
  }

  function stepCands(fromStep) {
    const remGws = gwIndices.slice(fromStep);
    const stepBans = banByStep[fromStep];
    const stepLocks = lockByStep[fromStep];
    const futureLocks = new Set();
    for (let s = fromStep; s < H; s++) {
      for (const id of lockByStep[s]) if (!stepBans.has(id)) futureLocks.add(id);
    }
    const out = {};
    for (const pos of POS_ORDER) {
      const scored = [];
      for (const p of cands[pos]) {
        if (stepBans.has(p.fpl_id)) continue;
        let s = 0;
        for (const gi of remGws) s += p.xpts[gi] || 0;
        scored.push({ p, s });
      }
      const top = [...scored].sort((a, b) => b.s - a.s).slice(0, pos === 'GK' ? 6 : 11);
      const cheap = [...scored].sort((a, b) => (a.p.price_t - b.p.price_t) || (b.s - a.s)).slice(0, pos === 'GK' ? 2 : 3);
      // Put locked players FIRST so twoMoves & threeMoves NEVER miss them
      const m = new Map();
      for (const id of stepLocks) {
        const lp = pool.get(id);
        if (lp && lp.position === pos && !stepBans.has(id)) m.set(id, lp);
      }
      for (const id of futureLocks) {
        const lp = pool.get(id);
        if (lp && lp.position === pos && !m.has(id)) m.set(id, lp);
      }
      for (const x of [...top, ...cheap]) if (!m.has(x.p.fpl_id)) m.set(x.p.fpl_id, x.p);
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
    accFlex: 0,
    accViol: 0,
    infeasPen: 0,
    soldEver: new Set(),
    churnPen: 0,
    history: [],
    priority: lookaheadFast(initIdx, 0) + futureFlexEst(initFt, -1),
  }];

  const workIdx = new Int16Array(15);
  const inSq = new Uint8Array(nSlots);
  const cc = new Uint8Array(fast.nClubs);

  for (let step = 0; step < H; step++) {
    const gi = gwIndices[step];
    const stepLocks = lockByStep[step];
    const stepBans = banByStep[step];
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
      const addFlex = rollBias > 0 ? ((step < H - 1 ? stepFlexW : termFlexW) * FT_BUFFER_CURVE[ftNext]) : 0;
      const accFlex = state.accFlex + addFlex;

      let stepViol = 0;
      if (stepLocks.size > 0 || stepBans.size > 0) {
        const sqSet = new Set(newSq);
        for (const id of stepLocks) if (!sqSet.has(id)) stepViol++;
        for (const id of stepBans) if (sqSet.has(id)) stepViol++;
      }
      const accViol = state.accViol + stepViol;
      const totalUsed = state.transfersUsed + k;
      const nextSoldForCheck = k > 0 ? new Set(state.soldEver) : state.soldEver;
      if (k > 0) for (let m = 0; m < k; m++) nextSoldForCheck.add(moves[m].outId);
      const infeasPen = futureInfeasibilityPen(newSq, newBank, ftNext, state.hitsUsed + hits, totalUsed, step, nextSoldForCheck);

      let addChurn = 0.01 * k;
      for (let m = 0; m < k; m++) {
        if (state.soldEver.has(moves[m].inId)) addChurn += 0.8;
      }
      const totalChurn = state.churnPen + addChurn;
      const priority = accEff + futureRem + accFlex + futureFlexEst(ftNext, step) - VIOL_PEN * accViol - infeasPen - totalChurn;
      const key = maxTotalTransfers != null
        ? `${canonicalKey(newSq)}|${ftNext}|${state.hitsUsed + hits}|${totalUsed}`
        : `${canonicalKey(newSq)}|${ftNext}|${state.hitsUsed + hits}`;
      const existing = nextMap.get(key);
      const better = !existing
        || accViol < existing.accViol
        || (accViol === existing.accViol && (
          priority > existing.priority + 1e-6
          || (Math.abs(priority - existing.priority) <= 1e-6 && newBank > existing.bank)
        ));
      if (better) {
        const ev = evalWeek(newSq, gi, pool, useBench);
        const accXi = state.accNetXiCap + ev.xiCap - hitPen;
        nextMap.set(key, {
          squad: newSq,
          sqIdx: newIdx,
          bank: newBank,
          ft: ftNext,
          hitsUsed: state.hitsUsed + hits,
          transfersUsed: totalUsed,
          accNetEff: state.accNetEff + ev.eff - hitPen,
          accNetXiCap: accXi,
          accFlex,
          accViol,
          infeasPen,
          soldEver: nextSoldForCheck,
          churnPen: totalChurn,
          priority,
          history: [
            ...state.history,
            {
              gwIdx: gi,
              squad: newSq,
              soldOrig: nextSoldForCheck,
              openSlots: [],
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

      const missingStepLocks = [];
      for (const id of stepLocks) {
        const lp = pool.get(id);
        if (lp && !inSq[lp.idx]) missingStepLocks.push(id);
      }

      const oneMoves = [];
      if (maxPerGw >= 1 && remBudget >= 1 && st.hitsUsed + Math.max(0, 1 - st.ft) <= maxTotalHits) {
        for (let i = 0; i < 15; i++) {
          const outId = sq[i];
          if (stepLocks.has(outId)) continue;
          const outP = pool.get(outId);
          const outIdx = outP.idx;
          const outClub = outP.club_id;
          const outSell = sellPriceOf(pool, outId, sellPrices, st.soldEver);
          const outBanBonus = stepBans.has(outId) ? VIOL_PEN : 0;
          const posList = cands[outP.position];
          for (let u = 0; u < posList.length; u++) {
            const inP = posList[u];
            if (inSq[inP.idx] || stepBans.has(inP.fpl_id)) continue;
            const nb = st.bank + outSell - inP.price_t;
            if (nb < 0) continue;
            if (inP.club_id !== outClub && cc[inP.club_id] >= 3) continue;
            const inLockBonus = stepLocks.has(inP.fpl_id) ? VIOL_PEN : 0;
            workIdx[i] = inP.idx;
            const la = lookaheadFast(workIdx, step) + outBanBonus + inLockBonus - (st.soldEver.has(inP.fpl_id) ? 0.8 : 0);
            oneMoves.push({ i, outId, inId: inP.fpl_id, inIdx: inP.idx, nb, la });
          }
          workIdx[i] = outIdx;
        }
        oneMoves.sort((a, b) => b.la - a.la);
        const keepOne = Math.min(hasAnyConstraints ? 18 : 14, oneMoves.length);
        for (let m = 0; m < keepOne; m++) {
          const o = oneMoves[m];
          const nsq = [...sq];
          nsq[o.i] = o.inId;
          const nIdx = new Int16Array(st.sqIdx);
          nIdx[o.i] = o.inIdx;
          consider(st, nsq, nIdx, [{ outId: o.outId, inId: o.inId }], o.nb);
        }
        // When upcoming future locks need cash, also keep top cash-raising 1-moves!
        if (hasFutureLocks[step] && oneMoves.length > keepOne) {
          const cashOnes = [...oneMoves].sort((a, b) => (b.nb - a.nb) || (b.la - a.la)).slice(0, 4);
          for (const o of cashOnes) {
            const nsq = [...sq];
            nsq[o.i] = o.inId;
            const nIdx = new Int16Array(st.sqIdx);
            nIdx[o.i] = o.inIdx;
            consider(st, nsq, nIdx, [{ outId: o.outId, inId: o.inId }], o.nb);
          }
        }
      }

      if (maxPerGw >= 2 && remBudget >= 2 && st.hitsUsed + Math.max(0, 2 - st.ft) <= maxTotalHits) {
        // Cover ALL non-locked squad slots (no blind spots!)
        const outSlots = [];
        for (let i = 0; i < 15; i++) {
          if (!stepLocks.has(sq[i])) outSlots.push(i);
        }

        const twoMoves = [];
        const scIds = {};
        for (const pos of POS_ORDER) scIds[pos] = new Set(sc[pos].map(p => p.fpl_id));
        for (let a = 0; a < outSlots.length; a++) {
          const i = outSlots[a];
          const out1 = pool.get(sq[i]);
          const out1Idx = out1.idx;
          const out1Club = out1.club_id;
          const out1Sell = sellPriceOf(pool, out1.fpl_id, sellPrices, st.soldEver);
          const fBonus1 = stepBans.has(out1.fpl_id) ? VIOL_PEN : 0;
          const list1 = sc[out1.position];
          for (let b = a + 1; b < outSlots.length; b++) {
            const j = outSlots[b];
            const out2 = pool.get(sq[j]);
            const out2Idx = out2.idx;
            const out2Club = out2.club_id;
            const out2Sell = sellPriceOf(pool, out2.fpl_id, sellPrices, st.soldEver);
            const fBonusOut = fBonus1 + (stepBans.has(out2.fpl_id) ? VIOL_PEN : 0);
            const list2 = sc[out2.position];
            const avail = st.bank + out1Sell + out2Sell;
            for (let u = 0; u < list1.length; u++) {
              const in1 = list1[u];
              if (inSq[in1.idx] || in1.price_t > avail - 38) continue;
              const t1 = in1.club_id;
              const c1Base = cc[t1] - (out1Club === t1 ? 1 : 0) - (out2Club === t1 ? 1 : 0) + 1;
              if (c1Base > 3) continue;
              const pen1 = st.soldEver.has(in1.fpl_id) ? 0.8 : 0;
              const lBonus1 = stepLocks.has(in1.fpl_id) ? VIOL_PEN : 0;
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
                const lBonus2 = stepLocks.has(in2.fpl_id) ? VIOL_PEN : 0;
                workIdx[j] = in2.idx;
                const la = lookaheadFast(workIdx, step) + fBonusOut + lBonus1 + lBonus2 - pen1 - (st.soldEver.has(in2.fpl_id) ? 0.8 : 0);
                twoMoves.push({ i, j, out1Id: out1.fpl_id, in1Id: in1.fpl_id, in1Idx: in1.idx, out2Id: out2.fpl_id, in2Id: in2.fpl_id, in2Idx: in2.idx, nb, la, cFix: fBonusOut + lBonus1 + lBonus2 });
              }
              workIdx[j] = out2Idx;
            }
            workIdx[i] = out1Idx;
          }
        }
        // Also guarantee top independent 1-moves (from full cands) are paired together
        const topOneLim = Math.min(10, oneMoves.length);
        for (let a = 0; a < topOneLim; a++) {
          const m1 = oneMoves[a];
          const out1 = pool.get(m1.outId), in1 = pool.get(m1.inId);
          for (let b = a + 1; b < topOneLim; b++) {
            const m2 = oneMoves[b];
            if (m2.i === m1.i || m2.inId === m1.inId) continue;
            const i = m1.i < m2.i ? m1.i : m2.i;
            const j = m1.i < m2.i ? m2.i : m1.i;
            const p1 = m1.i < m2.i ? { out: out1, inP: in1 } : { out: pool.get(m2.outId), inP: pool.get(m2.inId) };
            const p2 = m1.i < m2.i ? { out: pool.get(m2.outId), inP: pool.get(m2.inId) } : { out: out1, inP: in1 };
            if (scIds[p1.out.position].has(p1.inP.fpl_id) && scIds[p2.out.position].has(p2.inP.fpl_id)) continue;
            const nb = st.bank
              + sellPriceOf(pool, p1.out.fpl_id, sellPrices, st.soldEver)
              + sellPriceOf(pool, p2.out.fpl_id, sellPrices, st.soldEver)
              - p1.inP.price_t - p2.inP.price_t;
            if (nb < 0) continue;
            const t1 = p1.inP.club_id, t2 = p2.inP.club_id;
            const c1Base = cc[t1] - (p1.out.club_id === t1 ? 1 : 0) - (p2.out.club_id === t1 ? 1 : 0) + 1;
            if (c1Base > 3) continue;
            if (t2 === t1) { if (c1Base + 1 > 3) continue; }
            else if (cc[t2] - (p1.out.club_id === t2 ? 1 : 0) - (p2.out.club_id === t2 ? 1 : 0) + 1 > 3) continue;
            workIdx[i] = p1.inP.idx;
            workIdx[j] = p2.inP.idx;
            const cFix = (stepBans.has(p1.out.fpl_id) ? VIOL_PEN : 0)
              + (stepBans.has(p2.out.fpl_id) ? VIOL_PEN : 0)
              + (stepLocks.has(p1.inP.fpl_id) ? VIOL_PEN : 0)
              + (stepLocks.has(p2.inP.fpl_id) ? VIOL_PEN : 0);
            const la = lookaheadFast(workIdx, step) + cFix - (st.soldEver.has(p1.inP.fpl_id) ? 0.8 : 0) - (st.soldEver.has(p2.inP.fpl_id) ? 0.8 : 0);
            workIdx[i] = p1.out.idx;
            workIdx[j] = p2.out.idx;
            twoMoves.push({ i, j, out1Id: p1.out.fpl_id, in1Id: p1.inP.fpl_id, in1Idx: p1.inP.idx, out2Id: p2.out.fpl_id, in2Id: p2.inP.fpl_id, in2Idx: p2.inP.idx, nb, la, cFix });
          }
        }
        twoMoves.sort((a, b) => b.la - a.la);
        const topTwo = [];
        const topTwoKeys = new Set();
        const pushTopTwo = (t, nsq, nIdx, moves) => {
          const tk = `${t.i}:${t.in1Id}|${t.j}:${t.in2Id}`;
          if (topTwoKeys.has(tk)) return;
          topTwoKeys.add(tk);
          topTwo.push({ nsq, nIdx, moves, nb: t.nb, cFix: t.cFix || 0 });
        };
        const keepTwo = Math.min(hasAnyConstraints ? 18 : 14, twoMoves.length);
        for (let m = 0; m < keepTwo; m++) {
          const t = twoMoves[m];
          const nsq = [...sq];
          nsq[t.i] = t.in1Id;
          nsq[t.j] = t.in2Id;
          const nIdx = new Int16Array(st.sqIdx);
          nIdx[t.i] = t.in1Idx;
          nIdx[t.j] = t.in2Idx;
          const moves = [{ outId: t.out1Id, inId: t.in1Id }, { outId: t.out2Id, inId: t.in2Id }];
          consider(st, nsq, nIdx, moves, t.nb);
          if (m < 5) pushTopTwo(t, nsq, nIdx, moves);
        }
        // If step still has unaffordable missing locks (need 2 downgrades + 1 lock in 3 moves), seed cash-rich pairs too
        if ((missingStepLocks.length > 0 || hasFutureLocks[step]) && twoMoves.length > 5) {
          const cashTwos = [...twoMoves].sort((a, b) => (b.cFix - a.cFix) || (b.nb - a.nb) || (b.la - a.la)).slice(0, 4);
          for (const t of cashTwos) {
            const nsq = [...sq];
            nsq[t.i] = t.in1Id;
            nsq[t.j] = t.in2Id;
            const nIdx = new Int16Array(st.sqIdx);
            nIdx[t.i] = t.in1Idx;
            nIdx[t.j] = t.in2Idx;
            const moves = [{ outId: t.out1Id, inId: t.in1Id }, { outId: t.out2Id, inId: t.in2Id }];
            consider(st, nsq, nIdx, moves, t.nb);
            pushTopTwo(t, nsq, nIdx, moves);
          }
        }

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
            const baseCFix = base.cFix || 0;
            for (let k = 0; k < 15; k++) {
              const out3Id = bSq[k];
              if (stepLocks.has(out3Id) || out3Id === movedIn1 || out3Id === movedIn2) continue;
              const out3 = pool.get(out3Id);
              const out3Idx = out3.idx;
              const out3Club = out3.club_id;
              const out3Sell = sellPriceOf(pool, out3Id, sellPrices, st.soldEver);
              const out3Bonus = baseCFix + (stepBans.has(out3Id) ? VIOL_PEN : 0);
              const list3 = sc[out3.position];
              for (let r = 0; r < list3.length; r++) {
                const in3 = list3[r];
                if (in3Sq[in3.idx]) continue;
                const nb = base.nb + out3Sell - in3.price_t;
                if (nb < 0) continue;
                if (in3.club_id !== out3Club && cc3[in3.club_id] >= 3) continue;
                const in3Bonus = stepLocks.has(in3.fpl_id) ? VIOL_PEN : 0;
                w3[k] = in3.idx;
                const la = lookaheadFast(w3, step) + out3Bonus + in3Bonus - (st.soldEver.has(in3.fpl_id) ? 0.8 : 0);
                threeMoves.push({ base, k, out3Id, in3Id: in3.fpl_id, in3Idx: in3.idx, nb, la });
              }
              w3[k] = out3Idx;
            }
          }
          threeMoves.sort((a, b) => b.la - a.la);
          for (let m = 0; m < Math.min(hasAnyConstraints ? 10 : 6, threeMoves.length); m++) {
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

    const allNext = [...nextMap.values()].sort((a, b) =>
      (a.accViol - b.accViol) || (a.infeasPen - b.infeasPen) || (b.priority - a.priority)
    );
    if (hasFutureLocks[step] && allNext.length > beamWidth) {
      const mainCount = Math.max(4, beamWidth - 4);
      const chosen = allNext.slice(0, mainCount);
      const chosenSet = new Set(chosen);
      // Reserve 4 beam slots for highest cash/FT-flexible states to fund future locks
      const prep = allNext
        .filter(x => !chosenSet.has(x) && x.accViol === allNext[0].accViol && x.infeasPen === allNext[0].infeasPen)
        .sort((a, b) => ((b.bank + b.ft * 15) - (a.bank + a.ft * 15)) || (b.priority - a.priority))
        .slice(0, beamWidth - mainCount);
      beam = [...chosen, ...prep];
    } else {
      beam = allNext.slice(0, beamWidth);
    }
  }

  const best = beam[0];
  if (!best) return null;
  const unmetConstraints = [];
  for (let s = 0; s < H; s++) {
    const sqSet = new Set(best.history[s].squad);
    for (const id of lockByStep[s]) {
      if (!sqSet.has(id)) unmetConstraints.push({ type: 'lock', fpl_id: id, gwIdx: gwIndices[s], step: s });
    }
    for (const id of banByStep[s]) {
      if (sqSet.has(id)) unmetConstraints.push({ type: 'ban', fpl_id: id, gwIdx: gwIndices[s], step: s });
    }
  }
  return {
    mode: 'transfers',
    squad: best.squad,
    bankEnd: best.bank,
    ftEnd: best.ft,
    totalEff: best.accNetEff,
    totalXiCap: best.accNetXiCap,
    totalTransfers: best.transfersUsed,
    totalHits: best.hitsUsed,
    totalOpen: 0,
    unmetConstraints,
    weeks: best.history,
  };
}

function evaluateHoldPlan(pool, initSquad, initBankTenths, initFt, gwIndices, useBench = true, sellPrices = null) {
  return evaluateTransferLedger(pool, initSquad, initBankTenths, initFt, gwIndices, [], useBench, 4, null, sellPrices);
}

function _filterSellMap(sellPrices, keepSquad, soldOrig) {
  if (!sellPrices) return null;
  const keepSet = keepSquad ? new Set(keepSquad) : null;
  const out = new Map();
  for (const [id, val] of sellPrices.entries()) {
    if (soldOrig && soldOrig.has(id)) continue;
    if (keepSet && !keepSet.has(id)) continue;
    out.set(id, val);
  }
  return out.size ? out : null;
}

// Wildcard in chosen step wcStep (0..H-1): optimizes pre-WC punts, permanent WC rebuild, AND post-WC transfers!
function optimizeWithWildcard(pool, initSquad, initBankTenths, initFt, gwIndices, opts = {}) {
  const H = gwIndices.length;
  const wcStep = Math.max(0, Math.min(H - 1, Number(opts.wcStep ?? 0)));
  const useBench = opts.useBench !== false;
  const maxTotalHits = Number(opts.maxTotalHits ?? 3);
  const rollBias = Math.max(0, Math.min(1, Number(opts.rollBias ?? 0)));
  const maxPerGw = Number(opts.maxPerGw ?? 3);
  const sellPrices = normalizeSellPrices(opts.sellPrices);
  const lockByStep = Array.from({ length: H }, (_, s) => new Set(opts.lockByStep && opts.lockByStep[s] ? opts.lockByStep[s] : []));
  const banByStep = Array.from({ length: H }, (_, s) => new Set(opts.banByStep && opts.banByStep[s] ? opts.banByStep[s] : []));
  if (opts.locked) for (const id of opts.locked) for (let s = 0; s < H; s++) lockByStep[s].add(id);
  if (opts.excluded) for (const id of opts.excluded) for (let s = 0; s < H; s++) banByStep[s].add(id);

  // Guest / no loaded squad: standalone Wildcard across the full horizon
  if (!initSquad) {
    const wcLocks = new Set();
    const wcBans = new Set();
    for (let s = 0; s < H; s++) {
      for (const id of lockByStep[s]) wcLocks.add(id);
      for (const id of banByStep[s]) if (!wcLocks.has(id)) wcBans.add(id);
    }
    const budget = Number(opts.budgetTenths ?? 1000);
    const wc = optimizeWildcard(pool, gwIndices, budget, { locked: wcLocks, excluded: wcBans, useBench });
    if (!wc) return null;
    wc.weeks[0].chip = 'wildcard';
    wc.weeks[0].chipCost = wc.cost;
    wc.weeks[0].chipBudget = budget;
    wc.chip = { type: 'wildcard', step: 0, gwIdx: gwIndices[0], squad: [...wc.squad], cost: wc.cost, budget };
    wc.ftEnd = 1;
    wc.unmetConstraints = [];
    return wc;
  }

  let prePlan = null;
  let sqBefore = [...initSquad];
  let bankBefore = initBankTenths;
  let ftEntering = initFt;
  let soldBefore = new Set();
  let hitsUsed = 0;
  const unmet = [];

  if (wcStep > 0) {
    prePlan = optimizeTransferPlan(pool, initSquad, initBankTenths, initFt, gwIndices.slice(0, wcStep), {
      lockByStep: lockByStep.slice(0, wcStep),
      banByStep: banByStep.slice(0, wcStep),
      sellPrices,
      maxTotalHits,
      rollBias,
      maxPerGw,
      useBench,
    });
    if (prePlan) {
      const lastPre = prePlan.weeks[prePlan.weeks.length - 1];
      sqBefore = [...lastPre.squad];
      bankBefore = lastPre.bankAfter;
      ftEntering = lastPre.ftAfter;
      soldBefore = lastPre.soldOrig ? new Set(lastPre.soldOrig) : new Set();
      hitsUsed = prePlan.totalHits;
      for (const u of (prePlan.unmetConstraints || [])) unmet.push(u);
    }
  }

  const activeSellMap = _filterSellMap(sellPrices, sqBefore, soldBefore);
  const wcBudget = (wcStep === 0 && opts.budgetTenths != null)
    ? Number(opts.budgetTenths)
    : (squadCost(sqBefore, pool, activeSellMap) + bankBefore);

  const wc = optimizeWildcard(pool, gwIndices.slice(wcStep), wcBudget, {
    locked: lockByStep[wcStep],
    excluded: banByStep[wcStep],
    sellPrices: activeSellMap,
    useBench,
  });
  if (!wc) return null;

  const chipConfig = {
    type: 'wildcard',
    step: wcStep,
    gwIdx: gwIndices[wcStep],
    squad: [...wc.squad],
    cost: wc.cost,
    budget: wcBudget,
    customBudget: (wcStep === 0 && opts.budgetTenths != null) ? Number(opts.budgetTenths) : null,
  };
  const bankAfterWc = Math.max(0, wcBudget - wc.cost);
  const ftAfterWc = Math.max(1, Math.min(5, ftEntering));
  const postSellMap = _filterSellMap(activeSellMap, wc.squad, null);

  let postPlan = null;
  if (wcStep + 1 < H) {
    postPlan = optimizeTransferPlan(pool, wc.squad, bankAfterWc, ftAfterWc, gwIndices.slice(wcStep + 1), {
      lockByStep: lockByStep.slice(wcStep + 1),
      banByStep: banByStep.slice(wcStep + 1),
      sellPrices: postSellMap,
      maxTotalHits: Math.max(0, maxTotalHits - hitsUsed),
      rollBias,
      maxPerGw,
      useBench,
    });
    if (postPlan) {
      for (const u of (postPlan.unmetConstraints || [])) {
        unmet.push({ ...u, step: u.step + wcStep + 1 });
      }
    }
  }

  const movesByStep = Array.from({ length: H }, () => []);
  if (prePlan) for (let s = 0; s < wcStep; s++) movesByStep[s] = prePlan.weeks[s].moves.map(m => ({ outId: m.outId, inId: m.inId }));
  if (postPlan) for (let s = 0; s < postPlan.weeks.length; s++) movesByStep[wcStep + 1 + s] = postPlan.weeks[s].moves.map(m => ({ outId: m.outId, inId: m.inId }));

  const full = evaluateTransferLedger(pool, initSquad, initBankTenths, initFt, gwIndices, movesByStep, useBench, 4, null, sellPrices, chipConfig);
  full.unmetConstraints = unmet;

  // Also compute pure Hold-after-WC baseline for easy comparison
  const holdMoves = Array.from({ length: H }, (_, s) => (s < wcStep && prePlan ? prePlan.weeks[s].moves.map(m => ({ outId: m.outId, inId: m.inId })) : []));
  full.wcHoldPlan = evaluateTransferLedger(pool, initSquad, initBankTenths, initFt, gwIndices, holdMoves, useBench, 4, null, sellPrices, chipConfig);
  return full;
}

// Free Hit in chosen step fhStep (0..H-1): 1-GW optimal squad in fhStep, reverts immediately after, preserves banked FTs!
function optimizeWithFreeHit(pool, initSquad, initBankTenths, initFt, gwIndices, opts = {}) {
  const H = gwIndices.length;
  const fhStep = Math.max(0, Math.min(H - 1, Number(opts.fhStep ?? 0)));
  const useBench = opts.useBench !== false;
  const maxTotalHits = Number(opts.maxTotalHits ?? 3);
  const rollBias = Math.max(0, Math.min(1, Number(opts.rollBias ?? 0)));
  const maxPerGw = Number(opts.maxPerGw ?? 3);
  const sellPrices = normalizeSellPrices(opts.sellPrices);
  const lockByStep = Array.from({ length: H }, (_, s) => new Set(opts.lockByStep && opts.lockByStep[s] ? opts.lockByStep[s] : []));
  const banByStep = Array.from({ length: H }, (_, s) => new Set(opts.banByStep && opts.banByStep[s] ? opts.banByStep[s] : []));
  if (opts.locked) for (const id of opts.locked) lockByStep[fhStep].add(id);
  if (opts.excluded) for (const id of opts.excluded) banByStep[fhStep].add(id);

  // Guest / no loaded squad: build standalone 1-GW Free Hit for the chosen week
  if (!initSquad) {
    const budget = Number(opts.budgetTenths ?? 1000);
    const fh = optimizeWildcard(pool, [gwIndices[fhStep]], budget, {
      locked: lockByStep[fhStep],
      excluded: banByStep[fhStep],
      useBench,
    });
    if (!fh) return null;
    fh.mode = 'freehit';
    fh.weeks[0].chip = 'freehit';
    fh.weeks[0].chipCost = fh.cost;
    fh.weeks[0].chipBudget = budget;
    fh.chip = { type: 'freehit', step: 0, gwIdx: gwIndices[fhStep], squad: [...fh.squad], cost: fh.cost, budget };
    fh.ftEnd = 1;
    fh.unmetConstraints = [];
    return fh;
  }

  const nonFhSteps = [];
  for (let s = 0; s < H; s++) if (s !== fhStep) nonFhSteps.push(s);
  const unmet = [];
  let nonFhPlan = null;

  if (nonFhSteps.length > 0) {
    const nonFhGwi = nonFhSteps.map(s => gwIndices[s]);
    const nonFhLocks = nonFhSteps.map(s => lockByStep[s]);
    const nonFhBans = nonFhSteps.map(s => banByStep[s]);
    const nonFhInitFt = fhStep === 0 ? Math.max(1, Math.min(5, initFt)) : initFt;
    nonFhPlan = optimizeTransferPlan(pool, initSquad, initBankTenths, nonFhInitFt, nonFhGwi, {
      lockByStep: nonFhLocks,
      banByStep: nonFhBans,
      sellPrices,
      maxTotalHits,
      rollBias,
      maxPerGw,
      useBench,
    });
    if (nonFhPlan) {
      for (const u of (nonFhPlan.unmetConstraints || [])) {
        unmet.push({ ...u, step: nonFhSteps[u.step] });
      }
    }
  }

  // Determine exact squad, bank, and active selling prices entering the FH week
  let prevSq = [...initSquad];
  let prevBank = initBankTenths;
  let prevSold = new Set();
  if (fhStep > 0 && nonFhPlan) {
    const preWk = nonFhPlan.weeks[fhStep - 1];
    prevSq = [...preWk.squad];
    prevBank = preWk.bankAfter;
    prevSold = preWk.soldOrig ? new Set(preWk.soldOrig) : new Set();
  }
  const fhSellMap = _filterSellMap(sellPrices, prevSq, prevSold);
  const fhBudget = (fhStep === 0 && opts.budgetTenths != null)
    ? Number(opts.budgetTenths)
    : (squadCost(prevSq, pool, fhSellMap) + prevBank);

  const fh = optimizeWildcard(pool, [gwIndices[fhStep]], fhBudget, {
    locked: lockByStep[fhStep],
    excluded: banByStep[fhStep],
    sellPrices: fhSellMap,
    useBench,
  });
  if (!fh) return null;

  const chipConfig = {
    type: 'freehit',
    step: fhStep,
    gwIdx: gwIndices[fhStep],
    squad: [...fh.squad],
    cost: fh.cost,
    budget: fhBudget,
    customBudget: (fhStep === 0 && opts.budgetTenths != null) ? Number(opts.budgetTenths) : null,
  };

  const movesByStep = Array.from({ length: H }, () => []);
  if (nonFhPlan) {
    for (let k = 0; k < nonFhSteps.length; k++) {
      movesByStep[nonFhSteps[k]] = nonFhPlan.weeks[k].moves.map(m => ({ outId: m.outId, inId: m.inId }));
    }
  }
  const full = evaluateTransferLedger(pool, initSquad, initBankTenths, initFt, gwIndices, movesByStep, useBench, 4, null, sellPrices, chipConfig);
  full.unmetConstraints = unmet;
  return full;
}

// Optimize starting at `fromStep` (0..H-1) while keeping all prior steps (0..fromStep-1) fixed verbatim!
// Carries forward exact post-prefix squad, bank, remaining selling prices, soldOrig, and rollover FTs.
function optimizeFromStep(pool, initSquad, initBankTenths, initFt, gwIndices, opts = {}) {
  const H = gwIndices.length;
  const mode = opts.mode || 'transfers';
  const useBench = opts.useBench !== false;
  const maxTotalHits = Number(opts.maxTotalHits ?? 3);
  const rollBias = Math.max(0, Math.min(1, Number(opts.rollBias ?? 0)));
  const maxPerGw = Number(opts.maxPerGw ?? 3);
  const sellPrices = normalizeSellPrices(opts.sellPrices);
  const lockByStep = Array.from({ length: H }, (_, s) => new Set(opts.lockByStep && opts.lockByStep[s] ? opts.lockByStep[s] : []));
  const banByStep = Array.from({ length: H }, (_, s) => new Set(opts.banByStep && opts.banByStep[s] ? opts.banByStep[s] : []));
  const rawFrom = initSquad ? Math.max(0, Math.min(H - 1, Number(opts.fromStep ?? 0))) : 0;
  const wcStep = Math.max(0, Math.min(H - 1, Number(opts.wcStep ?? 0)));
  const fhStep = Math.max(0, Math.min(H - 1, Number(opts.fhStep ?? 0)));
  const effFrom = !initSquad
    ? 0
    : (mode === 'wildcard' ? Math.min(rawFrom, wcStep) : (mode === 'freehit' ? Math.min(rawFrom, fhStep) : rawFrom));

  if (effFrom === 0) {
    let plan = null;
    if (mode === 'wildcard') {
      plan = optimizeWithWildcard(pool, initSquad, initBankTenths, initFt, gwIndices, {
        wcStep,
        budgetTenths: opts.budgetTenths ?? null,
        lockByStep,
        banByStep,
        sellPrices,
        maxTotalHits,
        rollBias,
        maxPerGw,
        useBench,
      });
    } else if (mode === 'freehit') {
      plan = optimizeWithFreeHit(pool, initSquad, initBankTenths, initFt, gwIndices, {
        fhStep,
        budgetTenths: opts.budgetTenths ?? null,
        lockByStep,
        banByStep,
        sellPrices,
        maxTotalHits,
        rollBias,
        maxPerGw,
        useBench,
      });
    } else {
      plan = optimizeTransferPlan(pool, initSquad, initBankTenths, initFt, gwIndices, {
        lockByStep,
        banByStep,
        sellPrices,
        maxTotalHits,
        rollBias,
        maxPerGw,
        useBench,
      });
    }
    if (plan) {
      plan.optimizedFromStep = 0;
      plan.prefixTransfers = 0;
      plan.suffixTransfers = plan.totalTransfers;
      plan.suffixHits = plan.totalHits;
    }
    return { plan, fromStep: 0, prefixTransfers: 0, prefixChip: null, error: null };
  }

  // Evaluate frozen prefix [0 .. effFrom - 1]
  const preGwi = gwIndices.slice(0, effFrom);
  const preMovesRaw = Array.from({ length: effFrom }, (_, s) =>
    (opts.prefixMoves && opts.prefixMoves[s])
      ? opts.prefixMoves[s].map(m => ({ outId: m.outId, inId: m.inId }))
      : []
  );
  const prePendingRaw = Array.from({ length: effFrom }, (_, s) =>
    (opts.prefixPending && opts.prefixPending[s]) ? [...opts.prefixPending[s]] : []
  );
  // In transfers mode, preserve any active WC/FH chip already placed in a frozen prior week
  const keptChip = (mode === 'transfers' && opts.prefixChip && opts.prefixChip.step < effFrom
    && Array.isArray(opts.prefixChip.squad) && opts.prefixChip.squad.length === 15)
    ? { ...opts.prefixChip, squad: [...opts.prefixChip.squad] }
    : null;

  const pre = evaluateTransferLedger(
    pool, initSquad, initBankTenths, initFt, preGwi,
    preMovesRaw, useBench, 4, prePendingRaw, sellPrices, keptChip
  );
  if (pre.totalOpen > 0 || pre.squad.length !== 15) {
    const badWk = pre.weeks.find(w => (w.openSlots && w.openSlots.length > 0) || w.squad.length !== 15);
    return {
      plan: null,
      fromStep: effFrom,
      prefixTransfers: pre.totalTransfers,
      prefixChip: keptChip,
      error: 'open_slots_in_prefix',
      errorGwIdx: badWk ? badWk.gwIdx : preGwi[preGwi.length - 1],
    };
  }

  const sufSq = [...pre.squad];
  const sufBank = pre.bankEnd;
  const sufFt = pre.ftEnd;
  const sufSellPrices = _filterSellMap(sellPrices, sufSq, pre.soldOrigEnd);
  const sufGwi = gwIndices.slice(effFrom);
  const sufLocks = lockByStep.slice(effFrom);
  const sufBans = banByStep.slice(effFrom);

  let sufRes = null;
  let finalChip = keptChip;
  if (mode === 'wildcard') {
    const relWc = wcStep - effFrom;
    sufRes = optimizeWithWildcard(pool, sufSq, sufBank, sufFt, sufGwi, {
      wcStep: relWc,
      budgetTenths: (relWc === 0 && opts.budgetTenths != null) ? opts.budgetTenths : null,
      lockByStep: sufLocks,
      banByStep: sufBans,
      sellPrices: sufSellPrices,
      maxTotalHits,
      rollBias,
      maxPerGw,
      useBench,
    });
    if (!sufRes) return { plan: null, fromStep: effFrom, prefixTransfers: pre.totalTransfers, prefixChip: null, error: 'no_solution' };
    finalChip = sufRes.chip ? { ...sufRes.chip, step: sufRes.chip.step + effFrom } : null;
  } else if (mode === 'freehit') {
    const relFh = fhStep - effFrom;
    sufRes = optimizeWithFreeHit(pool, sufSq, sufBank, sufFt, sufGwi, {
      fhStep: relFh,
      budgetTenths: (relFh === 0 && opts.budgetTenths != null) ? opts.budgetTenths : null,
      lockByStep: sufLocks,
      banByStep: sufBans,
      sellPrices: sufSellPrices,
      maxTotalHits,
      rollBias,
      maxPerGw,
      useBench,
    });
    if (!sufRes) return { plan: null, fromStep: effFrom, prefixTransfers: pre.totalTransfers, prefixChip: null, error: 'no_solution' };
    finalChip = sufRes.chip ? { ...sufRes.chip, step: sufRes.chip.step + effFrom } : null;
  } else {
    sufRes = optimizeTransferPlan(pool, sufSq, sufBank, sufFt, sufGwi, {
      lockByStep: sufLocks,
      banByStep: sufBans,
      sellPrices: sufSellPrices,
      maxTotalHits,
      rollBias,
      maxPerGw,
      useBench,
    });
    if (!sufRes) return { plan: null, fromStep: effFrom, prefixTransfers: pre.totalTransfers, prefixChip: keptChip, error: 'no_solution' };
  }

  const combinedMoves = [
    ...pre.cleanMovesByStep.map(arr => arr.map(m => ({ outId: m.outId, inId: m.inId }))),
    ...sufRes.weeks.map(w => (w.moves || []).map(m => ({ outId: m.outId, inId: m.inId }))),
  ];
  const full = evaluateTransferLedger(
    pool, initSquad, initBankTenths, initFt, gwIndices,
    combinedMoves, useBench, 4, null, sellPrices, finalChip
  );
  full.unmetConstraints = (sufRes.unmetConstraints || []).map(u => ({ ...u, step: u.step + effFrom }));
  full.optimizedFromStep = effFrom;
  full.prefixTransfers = pre.totalTransfers;
  full.suffixTransfers = sufRes.totalTransfers;
  full.suffixHits = sufRes.totalHits;

  if (mode === 'wildcard' && sufRes.wcHoldPlan) {
    const wcHoldMoves = [
      ...pre.cleanMovesByStep.map(arr => arr.map(m => ({ outId: m.outId, inId: m.inId }))),
      ...sufRes.wcHoldPlan.weeks.map(w => (w.moves || []).map(m => ({ outId: m.outId, inId: m.inId }))),
    ];
    full.wcHoldPlan = evaluateTransferLedger(
      pool, initSquad, initBankTenths, initFt, gwIndices,
      wcHoldMoves, useBench, 4, null, sellPrices, finalChip
    );
  }
  return { plan: full, fromStep: effFrom, prefixTransfers: pre.totalTransfers, prefixChip: keptChip, error: null };
}
'''

OPTIMIZER_UI_JS = r'''
// === My Team & 1-5 Week Optimizer UI Controller ===
(function initOptimizerUI() {
  const WORKER_URL = report.meta.worker_url || "https://danielfindley-chatbot.danielfindley.workers.dev";
  const KITS = report.meta.kits || {};
  const GK_KIT = '#c6f432';
  const { pool, gws: GW_LIST } = buildPlayerPool(report);

  const ROLL_LABELS = { 0: 'Off', 0.35: 'Low', 0.65: 'Med', 1: 'High' };
  const LOCK_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3.2" y="7.2" width="9.6" height="6.8" rx="1.6"/><path d="M5.4 7.2V5a2.6 2.6 0 0 1 5.2 0v2.2"/></svg>';
  const BAN_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="5.6"/><path d="M4.2 11.8L11.8 4.2"/></svg>';

  const state = {
    tab: 'forecast',
    startGwIdx: 0,             // 0..GW_LIST.length-1 (index into GW_LIST)
    horizon: Math.min(5, GW_LIST.length),
    mode: 'transfers',         // 'transfers' | 'wildcard' | 'freehit'
    wcStep: 0,                 // 0..horizon-1 when mode === 'wildcard'
    fhStep: 0,                 // 0..horizon-1 when mode === 'freehit'
    activeChip: null,          // { type: 'wildcard'|'freehit', step, gwIdx, squad, cost, budget }
    useBench: true,
    rollBias: 0,               // 0 | 0.35 | 0.65 | 1
    maxHits: 3,
    ft: 1,
    drawerOpen: false,
    teamMeta: null,
    baseSquad: null,
    bankTenths: 0,
    budgetTenths: 1000,
    budgetEdited: false,
    purchasePrices: new Map(), // fpl_id -> buy price in tenths
    sellPrices: new Map(),     // fpl_id -> real FPL selling price in tenths
    acquiredGw: new Map(),     // fpl_id -> GW acquired
    rules: new Map(),          // fpl_id -> { type: 'lock'|'ban', scope: 'all'|'gw:<N>'|'from:<N>' }
    rulesDirty: false,
    // Multi-week editable ledger + open removed slots per step
    planMoves: Array.from({ length: GW_LIST.length }, () => []),
    pendingOut: Array.from({ length: GW_LIST.length }, () => []),
    focusedOpenOutId: null,    // when user clicks an empty '+ Add POS' slot on pitch
    plans: {},
    activePlanKey: 'custom',
    selectedStep: 0,
    lastOptimizeFromStep: 0,
    inspectorTab: 'squad',     // 'squad' | 'top'
    topPos: '',
    topSort: 'gw',             // 'gw' | 'horizon' | 'price' | 'value'
    topSortDir: 'desc',        // 'desc' | 'asc'
    topOnlyAffordable: false,
    topShowAll: false,
    topQuery: '',
    modalInId: null,
    dragPayload: null,
  };

  function activeGwIndices() {
    const start = Math.max(0, Math.min(GW_LIST.length - 1, state.startGwIdx));
    const len = Math.max(1, Math.min(state.horizon, GW_LIST.length - start));
    return Array.from({ length: len }, (_, i) => start + i);
  }

  function wkSellPriceT(wk, fid) {
    return sellPriceOf(pool, fid, state.sellPrices, wk && wk.soldOrig);
  }

  function wkPurchasePriceT(wk, fid) {
    if (state.purchasePrices.has(fid) && !(wk && wk.soldOrig && wk.soldOrig.has(fid))) {
      return state.purchasePrices.get(fid);
    }
    return pool.get(fid)?.price_t || 0;
  }

  function ruleAppliesToGw(rule, gwNum) {
    if (!rule) return false;
    if (rule.scope === 'all') return true;
    if (rule.scope.startsWith('gw:')) return Number(rule.scope.slice(3)) === gwNum;
    if (rule.scope.startsWith('from:')) return gwNum >= Number(rule.scope.slice(5));
    return false;
  }

  function ruleScopeLabel(scope) {
    if (scope === 'all') return 'All GWs';
    if (scope.startsWith('gw:')) return `GW${scope.slice(3)}`;
    if (scope.startsWith('from:')) return `GW${scope.slice(5)}+`;
    return scope;
  }

  function buildStepConstraints(gwi) {
    const H = gwi.length;
    const lockByStep = Array.from({ length: H }, () => new Set());
    const banByStep = Array.from({ length: H }, () => new Set());
    const wcLocked = new Set();
    const wcExcluded = new Set();
    for (const [fid, rule] of state.rules.entries()) {
      let anyMatch = false;
      for (let s = 0; s < H; s++) {
        const gwNum = GW_LIST[gwi[s]];
        if (ruleAppliesToGw(rule, gwNum)) {
          anyMatch = true;
          if (rule.type === 'lock') lockByStep[s].add(fid);
          else banByStep[s].add(fid);
        }
      }
      if (anyMatch || state.mode === 'wildcard') {
        if (rule.type === 'lock') wcLocked.add(fid);
        else wcExcluded.add(fid);
      }
    }
    return { lockByStep, banByStep, wcLocked, wcExcluded };
  }

  function renderConstraintsBar() {
    const bar = document.getElementById('constraintsBar');
    if (state.rules.size === 0) {
      bar.hidden = true;
      bar.innerHTML = '';
      return;
    }
    bar.hidden = false;
    const gwi = activeGwIndices();
    const activeGws = gwi.map(i => GW_LIST[i]);
    const isGuestChip = !state.baseSquad && state.mode !== 'transfers';

    const scopeOptionsHtml = (curScope) => {
      const opts = [['all', 'All GWs']];
      for (const gw of activeGws) opts.push([`gw:${gw}`, `GW${gw}`]);
      for (let i = 1; i < activeGws.length - 1; i++) opts.push([`from:${activeGws[i]}`, `GW${activeGws[i]}+`]);
      // Preserve an out-of-horizon scope cleanly if user shrunk horizon
      if (!opts.some(([v]) => v === curScope)) opts.push([curScope, ruleScopeLabel(curScope)]);
      return opts.map(([v, lbl]) => `<option value="${v}"${v === curScope ? ' selected' : ''}>${lbl}</option>`).join('');
    };

    const pills = [...state.rules.entries()].map(([fid, rule]) => {
      const p = pool.get(fid);
      if (!p) return '';
      const icon = rule.type === 'lock' ? LOCK_SVG : BAN_SVG;
      const scopeCtrl = isGuestChip
        ? ''
        : `<select class="rule-scope" data-rule-fid="${fid}" aria-label="Gameweek scope for ${esc(p.web_name)}">${scopeOptionsHtml(rule.scope)}</select>`;
      return `<span class="rule-pill ${rule.type}">${icon}<b>${esc(p.web_name)}</b>${scopeCtrl}<button type="button" class="rule-x" data-rule-del="${fid}" title="Remove rule" aria-label="Remove rule for ${esc(p.web_name)}">×</button></span>`;
    }).join('');

    const cFrom = defaultConstraintsFromStep(gwi);
    const applyLbl = cFrom > 0
      ? (state.rulesDirty ? `Apply &amp; Optimize from GW${GW_LIST[gwi[cFrom]]}` : `Re-optimize from GW${GW_LIST[gwi[cFrom]]}`)
      : (state.rulesDirty ? 'Apply &amp; Optimize' : 'Re-optimize');
    const applyBtn = state.baseSquad || state.mode !== 'transfers'
      ? `<button type="button" class="btn btn-sm ${state.rulesDirty ? 'btn-accent' : ''}" data-rules-act="apply">${applyLbl}</button>`
      : '';
    bar.innerHTML = `<span class="rules-lbl">Locks &amp; Bans</span>${pills}<span class="rules-actions">${applyBtn}<button type="button" class="btn-link" data-rules-act="clear" style="font-size:12px">Clear all</button></span>`;
  }

  function hasPrefixActivityBefore(step) {
    if (!state.baseSquad || step <= 0) return false;
    const plan = state.plans[state.activePlanKey] || state.plans.custom;
    if (plan && plan.weeks) {
      for (let s = 0; s < Math.min(step, plan.weeks.length); s++) {
        const w = plan.weeks[s];
        if ((w.moves && w.moves.length > 0) || (w.openSlots && w.openSlots.length > 0) || w.chip) return true;
      }
      return false;
    }
    for (let s = 0; s < step; s++) {
      if ((state.planMoves[s] && state.planMoves[s].length > 0) || (state.pendingOut[s] && state.pendingOut[s].length > 0)) return true;
    }
    return Boolean(state.activeChip && state.activeChip.step < step);
  }

  function defaultConstraintsFromStep(gwi) {
    if (!state.baseSquad) return 0;
    const sel = Math.min(state.selectedStep, gwi.length - 1);
    if (sel > 0 && hasPrefixActivityBefore(sel)) return sel;
    if (state.lastOptimizeFromStep > 0) return Math.min(state.lastOptimizeFromStep, gwi.length - 1);
    return 0;
  }

  function toggleRule(fid, type) {
    const p = pool.get(fid);
    if (!p) return;
    const gwi = activeGwIndices();
    const step = Math.min(state.selectedStep, gwi.length - 1);
    const curGw = GW_LIST[gwi[step]];
    const inBase = Boolean(state.baseSquad && state.baseSquad.includes(fid));
    const isGuestChip = !state.baseSquad && state.mode !== 'transfers';
    const cur = state.rules.get(fid);

    if (cur && cur.type === type && (isGuestChip || ruleAppliesToGw(cur, curGw))) {
      state.rules.delete(fid);
      state.rulesDirty = true;
      setStatus(`Removed ${type} on <b>${esc(p.web_name)}</b>.`, 'ok');
    } else if (cur && cur.type === type && !isGuestChip) {
      // Already has this rule on another GW -> expand cleanly to cover current GW too
      let nextScope = 'all';
      if (cur.scope.startsWith('gw:')) {
        const prevGw = Number(cur.scope.slice(3));
        if (curGw > prevGw) nextScope = `from:${prevGw}`;
      }
      state.rules.set(fid, { type, scope: nextScope });
      state.rulesDirty = true;
      setStatus(`Updated ${type} on <b>${esc(p.web_name)}</b> to <b>${ruleScopeLabel(nextScope)}</b> — click <b>Apply &amp; Optimize</b> to solve around it.`, 'ok');
    } else {
      let scope = 'all';
      if (!isGuestChip) {
        if (type === 'lock') {
          scope = (step === 0 && inBase && state.mode === 'transfers') ? 'all' : `gw:${curGw}`;
        } else {
          scope = (step > 0 && inBase) ? `from:${curGw}` : 'all';
        }
      }
      state.rules.set(fid, { type, scope });
      state.rulesDirty = true;
      const verb = type === 'lock' ? 'Locked' : 'Banned';
      const scopeTxt = isGuestChip ? (state.mode === 'freehit' ? 'Free Hit' : 'Wildcard') : ruleScopeLabel(scope);
      setStatus(`${verb} <b>${esc(p.web_name)}</b> (${scopeTxt}) — click <b>Apply &amp; Optimize</b> to solve around it.`, 'ok');
    }
    updateControls();
    if (state.plans[state.activePlanKey]) renderWorkspace();
  }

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

  function updateControls() {
    const maxH = Math.max(1, GW_LIST.length - state.startGwIdx);
    if (state.horizon > maxH) state.horizon = maxH;
    const gwi = activeGwIndices();
    const h = gwi.length;
    const isWc = state.mode === 'wildcard';
    const isFh = state.mode === 'freehit';
    const isChip = isWc || isFh;
    const hasTeam = state.baseSquad != null;

    // Populate Start GW selector (e.g. GW18..GW22) and disable out-of-range Horizon buttons
    const startSeg = document.getElementById('startGwSeg');
    startSeg.innerHTML = GW_LIST.map((gw, i) =>
      `<button type="button" data-sidx="${i}" class="${i === state.startGwIdx ? 'on' : ''}">GW${gw}</button>`
    ).join('');
    document.querySelectorAll('#horizonSeg button').forEach(b => {
      const hv = Number(b.dataset.h);
      b.disabled = hv > maxH;
      b.classList.toggle('on', hv === h);
    });

    if (state.wcStep >= h) state.wcStep = h - 1;
    const availFhGwi = (!hasTeam && isFh)
      ? Array.from({ length: maxH }, (_, i) => state.startGwIdx + i)
      : gwi;
    if (state.fhStep >= availFhGwi.length) state.fhStep = availFhGwi.length - 1;
    const chipGwi = isFh ? availFhGwi : gwi;
    const activeChipStep = isWc ? state.wcStep : state.fhStep;
    const chipGwNum = GW_LIST[chipGwi[activeChipStep]] ?? GW_LIST[gwi[0]];
    const startGwNum = GW_LIST[gwi[0]];
    const endGwNum = GW_LIST[gwi[h - 1]];

    const optBtn = document.getElementById('btnOptimize');
    const selStep = hasTeam ? Math.min(state.selectedStep, h - 1) : 0;
    const selGwNum = GW_LIST[gwi[selStep]];
    const prevSpan = selStep === 1
      ? `GW${startGwNum}`
      : (selStep > 1 ? `GW${startGwNum}–GW${GW_LIST[gwi[selStep - 1]]}` : '');
    const sufSpan = selStep === h - 1 ? `GW${selGwNum}` : `GW${selGwNum}–GW${endGwNum}`;
    if (isWc) {
      const effFrom = hasTeam ? Math.min(selStep, state.wcStep) : 0;
      if (hasTeam && effFrom > 0) {
        const effGw = GW_LIST[gwi[effFrom]];
        const keptSpan = effFrom === 1 ? `GW${startGwNum}` : `GW${startGwNum}–GW${GW_LIST[gwi[effFrom - 1]]}`;
        optBtn.textContent = `Optimize from GW${effGw} · WC`;
        optBtn.title = `Keep ${keptSpan} moves as planned and optimize GW${chipGwNum} Wildcard + GW${effGw}–GW${endGwNum}`;
      } else {
        optBtn.textContent = hasTeam
          ? (h > 1 ? `Optimize WC (GW${chipGwNum})` : `Build GW${chipGwNum} Wildcard`)
          : (h > 1 ? `Build GW${startGwNum}–${endGwNum} WC` : `Build GW${startGwNum} Wildcard`);
        optBtn.title = '';
      }
    } else if (isFh) {
      const effFrom = hasTeam ? Math.min(selStep, state.fhStep) : 0;
      if (hasTeam && effFrom > 0) {
        const effGw = GW_LIST[gwi[effFrom]];
        const keptSpan = effFrom === 1 ? `GW${startGwNum}` : `GW${startGwNum}–GW${GW_LIST[gwi[effFrom - 1]]}`;
        optBtn.textContent = `Optimize from GW${effGw} · FH`;
        optBtn.title = `Keep ${keptSpan} moves as planned and optimize GW${chipGwNum} Free Hit + GW${effGw}–GW${endGwNum}`;
      } else {
        optBtn.textContent = hasTeam && h > 1
          ? `Optimize FH (GW${chipGwNum})`
          : `Build GW${chipGwNum} Free Hit`;
        optBtn.title = '';
      }
    } else if (hasTeam && selStep > 0) {
      optBtn.textContent = selStep === h - 1 ? `Optimize GW${selGwNum} Only` : `Optimize from GW${selGwNum}`;
      optBtn.title = `Keep ${prevSpan} transfers as planned and optimize ${sufSpan} from your ${prevSpan} squad`;
    } else {
      optBtn.textContent = h === 1
        ? `Optimize GW${startGwNum}`
        : (state.startGwIdx > 0 ? `Optimize GW${startGwNum}–${endGwNum}` : `Optimize ${h} Weeks`);
      optBtn.title = '';
    }

    // Show WC Week / FH Week picker when user has a team & horizon > 1, or in guest Free Hit mode
    const showChipWeek = (isWc && hasTeam && h > 1) || (isFh && ((hasTeam && h > 1) || (!hasTeam && availFhGwi.length > 1)));
    const chipWeekGroup = document.getElementById('chipWeekGroup');
    chipWeekGroup.hidden = !showChipWeek;
    if (showChipWeek) {
      document.getElementById('chipWeekLabel').textContent = isWc ? 'WC Week' : 'FH Week';
      const seg = document.getElementById('chipWeekSeg');
      seg.innerHTML = chipGwi.map((gi, s) =>
        `<button type="button" data-cstep="${s}" class="${s === activeChipStep ? 'on' : ''}">GW${GW_LIST[gi]}</button>`
      ).join('');
    }

    const showTransferControls = !isChip || (hasTeam && h > 1);
    document.getElementById('rollBiasGroup').hidden = !showTransferControls;
    document.getElementById('ftGroup').hidden = !showTransferControls;
    document.getElementById('hitsGroup').hidden = !showTransferControls;
    document.getElementById('bankGroup').hidden = !hasTeam && isChip;

    // Guest chip mode shows Budget in main bar; loaded team puts custom Chip Budget override inside Options drawer
    document.getElementById('budgetGroup').hidden = !(isChip && !hasTeam);
    document.getElementById('drawerBudgetGroup').hidden = !(isChip && hasTeam);
    const bLbl = isFh ? 'FH Budget (£m)' : 'WC Budget (£m)';
    document.getElementById('budgetLabel').textContent = bLbl;
    document.getElementById('drawerBudgetLabel').textContent = bLbl;

    document.getElementById('ftVal').textContent = `${state.ft} FT`;
    document.getElementById('ftMinus').disabled = state.ft <= 0;
    document.getElementById('ftPlus').disabled = state.ft >= 5;

    syncSeg('modeSeg', 'mode', state.mode);
    document.getElementById('optDrawer').hidden = !state.drawerOpen;
    document.getElementById('btnOptions').classList.toggle('open', state.drawerOpen);
    document.getElementById('btnOptions').setAttribute('aria-expanded', String(state.drawerOpen));
    const hasCustomOpts = state.maxHits === 0 || !state.useBench || state.rules.size > 0 || state.budgetEdited || state.startGwIdx > 0;
    document.getElementById('optDot').hidden = !hasCustomOpts;
    document.getElementById('btnResetConstraints').hidden = state.rules.size === 0;
    renderConstraintsBar();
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

  function syncBanner() {
    const el = document.getElementById('teamBanner');
    if (!state.baseSquad) { el.hidden = true; return; }
    el.hidden = false;
    const bank = (state.bankTenths / 10).toFixed(1);
    const m = state.teamMeta;
    if (m) {
      const orTxt = m.overall_rank ? `<span class="sep">·</span><span>OR <b>${Number(m.overall_rank).toLocaleString()}</b></span>` : '';
      const sellVal = (squadCost(state.baseSquad, pool, state.sellPrices) / 10).toFixed(1);
      const mktVal = (squadCost(state.baseSquad, pool) / 10).toFixed(1);
      const valTxt = state.sellPrices.size > 0 && sellVal !== mktVal
        ? `<span class="sep">·</span><span title="Total sellable squad value (TV £${mktVal}m)">Sell <b>£${sellVal}m</b></span>`
        : '';
      el.innerHTML = `<strong>${esc(m.team_name)}</strong>${orTxt}${valTxt}<span class="sep">·</span><span>ITB <b>£${bank}m</b></span>`;
    } else {
      el.innerHTML = `<strong>£100m Template</strong><span class="sep">·</span><span>ITB <b>£${bank}m</b></span>`;
    }
  }

  function rebuildLedgerPlans(keepActive = true) {
    if (!state.baseSquad) return;
    const gwi = activeGwIndices();
    const chipCfg = (state.activeChip && state.activeChip.step < gwi.length) ? state.activeChip : null;
    const hold = evaluateHoldPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.useBench, state.sellPrices);
    const custom = evaluateTransferLedger(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.planMoves, state.useBench, 4, state.pendingOut, state.sellPrices, chipCfg);
    for (let s = 0; s < gwi.length; s++) {
      state.planMoves[s] = custom.cleanMovesByStep[s] || [];
      state.pendingOut[s] = custom.cleanPendingByStep[s] || [];
    }
    // Clear focus if that open slot was filled/removed
    const curOpen = custom.weeks[state.selectedStep]?.openSlots || [];
    if (state.focusedOpenOutId != null && !curOpen.some(o => o.outId === state.focusedOpenOutId)) {
      state.focusedOpenOutId = null;
    }
    state.plans.hold = hold;
    state.plans.custom = custom;
    if (!keepActive || !state.plans[state.activePlanKey]) state.activePlanKey = 'custom';
    updateControls();
    renderWorkspace();
    return custom;
  }

  function seedMovesFromPlan(planObj) {
    state.planMoves = Array.from({ length: GW_LIST.length }, () => []);
    state.pendingOut = Array.from({ length: GW_LIST.length }, () => []);
    state.focusedOpenOutId = null;
    if (planObj && planObj.weeks) {
      for (let s = 0; s < planObj.weeks.length; s++) {
        state.planMoves[s] = (planObj.weeks[s].moves || []).map(m => ({ outId: m.outId, inId: m.inId }));
      }
    }
  }

  function ensureEditableLedger() {
    if (state.activePlanKey !== 'custom') {
      const src = state.plans[state.activePlanKey];
      if (src) {
        state.activeChip = src.chip ? { ...src.chip, squad: [...src.chip.squad] } : null;
        seedMovesFromPlan(src);
      }
      state.activePlanKey = 'custom';
    }
  }

  // Max price affordable for filling a specific open slot (reserving min price for any OTHER open slots)
  function maxAffordableForOpenSlot(wk, targetOutId) {
    const minP = pool._fast.minPriceByPos;
    let reserve = 0;
    for (const os of (wk.openSlots || [])) {
      if (os.outId !== targetOutId) reserve += (minP[os.position] || 40);
    }
    return Math.max(0, wk.bankAfter - reserve);
  }

  // Check adding `inId` into an already-removed open slot `outId`
  function checkFillOpenSlot(wk, outId, inId) {
    const inP = pool.get(inId);
    const slot = (wk.openSlots || []).find(o => o.outId === outId);
    if (!inP || !slot) return { ok: false, reason: 'No open slot' };
    if (inP.position !== slot.position) return { ok: false, reason: `${inP.position} ≠ ${slot.position}` };
    if (wk.squad.includes(inId)) return { ok: false, reason: 'Already owned' };
    const maxAff = maxAffordableForOpenSlot(wk, outId);
    if (inP.price_t > maxAff) return { ok: false, reason: `Need £${((inP.price_t - maxAff) / 10).toFixed(1)}m` };
    const cc = clubCounts(wk.squad, pool);
    if ((cc.get(inP.team_short) || 0) >= 3) return { ok: false, reason: `Max 3 ${inP.team_short}` };
    return { ok: true, nb: wk.bankAfter - inP.price_t };
  }

  // Check direct swap (outId currently on pitch -> inId)
  function checkMoveValidity(wk, outId, inId) {
    const outP = pool.get(outId), inP = pool.get(inId);
    if (!outP || !inP) return { ok: false, reason: 'Invalid player' };
    if (outId === inId) return { ok: false, reason: 'Same player' };
    if (outP.position !== inP.position) return { ok: false, reason: `${inP.position} ≠ ${outP.position}` };
    if (!wk.squad.includes(outId)) return { ok: false, reason: 'Not in squad' };
    if (wk.squad.includes(inId)) return { ok: false, reason: 'Already owned' };
    const minP = pool._fast.minPriceByPos;
    let reserve = 0;
    for (const os of (wk.openSlots || [])) reserve += (minP[os.position] || 40);
    const chipEffT = (fid) => {
      if (wk.chip && wk.enteringSquad && wk.enteringSquad.includes(fid) && state.sellPrices.has(fid) && !(wk.enteringSoldOrig && wk.enteringSoldOrig.has(fid))) {
        return state.sellPrices.get(fid);
      }
      return pool.get(fid).price_t;
    };
    const outSell = wk.chip ? chipEffT(outId) : wkSellPriceT(wk, outId);
    const inCost = wk.chip ? chipEffT(inId) : inP.price_t;
    const avail = wk.bankAfter + outSell - reserve;
    if (inCost > avail) return { ok: false, reason: `Need £${((inCost - avail) / 10).toFixed(1)}m` };
    const cc = clubCounts(wk.squad, pool);
    if (inP.team_short !== outP.team_short && (cc.get(inP.team_short) || 0) >= 3) {
      return { ok: false, reason: `Max 3 ${inP.team_short}` };
    }
    return { ok: true, nb: wk.bankAfter + outSell - inCost };
  }

  // Remove a player from selected GW -> leaves an empty '+ Add <POS>' slot & frees their budget!
  function removePlayerFromStep(step, outId) {
    if (!state.baseSquad) return;
    ensureEditableLedger();
    const outP = pool.get(outId);
    if (!outP) return;

    // If outId was brought in during THIS same step, convert {origOut -> outId} into pending removal of origOut
    const sameStepMoveIdx = state.planMoves[step].findIndex(m => m.inId === outId);
    let slotOutId = outId;
    if (sameStepMoveIdx >= 0) {
      slotOutId = state.planMoves[step][sameStepMoveIdx].outId;
      state.planMoves[step].splice(sameStepMoveIdx, 1);
    }
    if (!state.pendingOut[step].includes(slotOutId)) {
      state.pendingOut[step].push(slotOutId);
    }

    // Auto-focus the newly opened slot and show All Players filtered to that position
    state.focusedOpenOutId = slotOutId;
    state.inspectorTab = 'top';
    state.topPos = outP.position;
    state.topShowAll = false;
    syncSeg('topPosSeg', 'pos', state.topPos);

    const updated = rebuildLedgerPlans(true);
    const wk = updated.weeks[step];
    const gwNum = GW_LIST[wk.gwIdx];
    setStatus(`Removed <b>${esc(outP.web_name)}</b> in GW${gwNum} (ITB now <b>£${(wk.bankAfter / 10).toFixed(1)}m</b>) — click <b>+ Add</b> or drag any ${outP.position} into the open slot.`, 'ok');
  }

  // Undo a pending empty slot removal (restores the removed player)
  function undoPendingRemove(step, outId) {
    if (!state.baseSquad) return;
    ensureEditableLedger();
    const idx = state.pendingOut[step].indexOf(outId);
    if (idx >= 0) state.pendingOut[step].splice(idx, 1);
    if (state.focusedOpenOutId === outId) state.focusedOpenOutId = null;
    rebuildLedgerPlans(true);
    setStatus(`Restored <b>${esc(pool.get(outId)?.web_name || '')}</b> to squad.`, 'ok');
  }

  // Fill an open slot (outId in pendingOut[step]) with inId
  function fillOpenSlot(step, outId, inId) {
    if (!state.baseSquad) return false;
    ensureEditableLedger();
    const gwi = activeGwIndices();
    const chipCfg = (state.activeChip && state.activeChip.step < gwi.length) ? state.activeChip : null;
    const curPlan = evaluateTransferLedger(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.planMoves, state.useBench, 4, state.pendingOut, state.sellPrices, chipCfg);
    const wk = curPlan.weeks[step];
    const inP = pool.get(inId);

    // Restoring the exact same player cancels the removal with 0 transfers!
    if (inId === outId) {
      undoPendingRemove(step, outId);
      return true;
    }

    const chk = checkFillOpenSlot(wk, outId, inId);
    if (!chk.ok) {
      setStatus(`Cannot add ${esc(inP?.web_name || '')}: ${esc(chk.reason)}.`, 'err');
      return false;
    }
    const pIdx = state.pendingOut[step].indexOf(outId);
    if (pIdx >= 0) state.pendingOut[step].splice(pIdx, 1);
    state.planMoves[step].push({ outId, inId });
    if (state.focusedOpenOutId === outId) state.focusedOpenOutId = null;

    const updated = rebuildLedgerPlans(true);
    const nextOpen = updated.weeks[step]?.openSlots || [];
    if (nextOpen.length > 0) {
      state.focusedOpenOutId = nextOpen[0].outId;
      state.topPos = nextOpen[0].position;
      syncSeg('topPosSeg', 'pos', state.topPos);
      renderWorkspace();
    }
    const hold = state.plans.hold;
    const netGain = updated.totalEff - hold.totalEff;
    const outP = pool.get(outId);
    const gwNum = GW_LIST[gwi[step]];
    setStatus(
      `GW${gwNum}: <b>${esc(outP.web_name)} → ${esc(inP.web_name)}</b> · Total <b>${updated.totalEff.toFixed(1)} pts</b> (${netGain >= 0 ? '+' : ''}${netGain.toFixed(1)} vs hold).`,
      'ok'
    );
    return true;
  }

  // Direct swap (drag onto occupied player or pick from modal — works in normal AND WC/FH chip weeks!)
  function scheduleTransfer(step, outId, inId) {
    if (!state.baseSquad) return false;
    ensureEditableLedger();
    const gwi = activeGwIndices();
    const chipCfg = (state.activeChip && state.activeChip.step < gwi.length) ? state.activeChip : null;
    const curPlan = evaluateTransferLedger(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.planMoves, state.useBench, 4, state.pendingOut, state.sellPrices, chipCfg);
    const wk = curPlan.weeks[step];
    const chk = checkMoveValidity(wk, outId, inId);
    if (!chk.ok) {
      setStatus(`Cannot transfer ${esc(pool.get(outId)?.web_name || '')} → ${esc(pool.get(inId)?.web_name || '')}: ${esc(chk.reason)}.`, 'err');
      return false;
    }
    const outP = pool.get(outId), inP = pool.get(inId);
    const gwNum = GW_LIST[gwi[step]];
    if (chipCfg && chipCfg.step === step) {
      const idx = state.activeChip.squad.indexOf(outId);
      if (idx < 0) return false;
      state.activeChip.squad[idx] = inId;
      const updated = rebuildLedgerPlans(true);
      if (updated && updated.chip) state.activeChip.cost = updated.chip.cost;
      const hold = state.plans.hold;
      const netGain = updated.totalEff - hold.totalEff;
      const chipLbl = chipCfg.type === 'freehit' ? 'Free Hit' : 'Wildcard';
      setStatus(
        `GW${gwNum} ${chipLbl}: <b>${esc(outP.web_name)} → ${esc(inP.web_name)}</b> · Total <b>${updated.totalEff.toFixed(1)} pts</b> (${netGain >= 0 ? '+' : ''}${netGain.toFixed(1)} vs hold).`,
        'ok'
      );
      return true;
    }
    state.planMoves[step].push({ outId, inId });
    const updated = rebuildLedgerPlans(true);
    const hold = state.plans.hold;
    const netGain = updated.totalEff - hold.totalEff;
    const dropMsg = updated.droppedDownstream ? ` (cleared ${updated.droppedDownstream} conflicting later move${updated.droppedDownstream === 1 ? '' : 's'})` : '';
    setStatus(
      `GW${gwNum}: <b>${esc(outP.web_name)} → ${esc(inP.web_name)}</b>${dropMsg} · Total <b>${updated.totalEff.toFixed(1)} pts</b> (${netGain >= 0 ? '+' : ''}${netGain.toFixed(1)} vs hold).`,
      'ok'
    );
    return true;
  }

  function cancelTransfer(step, moveIdx) {
    if (!state.baseSquad) return;
    ensureEditableLedger();
    const mv = state.planMoves[step]?.[moveIdx];
    if (!mv) return;
    state.planMoves[step].splice(moveIdx, 1);
    const updated = rebuildLedgerPlans(true);
    const outP = pool.get(mv.outId), inP = pool.get(mv.inId);
    const gwNum = GW_LIST[activeGwIndices()[step]];
    const dropMsg = updated.droppedDownstream ? ` (+ ${updated.droppedDownstream} dependent later move${updated.droppedDownstream === 1 ? '' : 's'})` : '';
    setStatus(`Cancelled GW${gwNum} transfer <b>${esc(outP.web_name)} → ${esc(inP.web_name)}</b>${dropMsg}.`, 'ok');
  }

  function cancelAllTransfers() {
    if (!state.baseSquad) return;
    state.planMoves = Array.from({ length: GW_LIST.length }, () => []);
    state.pendingOut = Array.from({ length: GW_LIST.length }, () => []);
    state.activeChip = null;
    state.focusedOpenOutId = null;
    state.lastOptimizeFromStep = 0;
    state.activePlanKey = 'custom';
    rebuildLedgerPlans(true);
    setStatus('Cleared all transfers and active chip — back to your base squad.', 'ok');
  }

  function runOptimize(explicitFromStep = null) {
    const gwi = activeGwIndices();
    state.bankTenths = Math.max(0, Math.round(Number(document.getElementById('bankInput').value || 0) * 10));
    const rawBudgetEl = state.baseSquad ? document.getElementById('drawerBudgetInput') : document.getElementById('budgetInput');
    state.budgetTenths = Math.max(800, Math.round(Number(rawBudgetEl.value || 100) * 10));

    if (state.mode === 'transfers' && !state.baseSquad) {
      setStatus('Load your FPL Team ID or click "or try £100m template" first.', 'err');
      return;
    }

    const reqFromStep = state.baseSquad
      ? Math.max(0, Math.min(gwi.length - 1, explicitFromStep != null ? Number(explicitFromStep) : state.selectedStep))
      : 0;
    if (reqFromStep > 0) ensureEditableLedger();

    const btn = document.getElementById('btnOptimize');
    btn.disabled = true;
    btn.textContent = 'Optimizing…';

    setTimeout(() => {
      try {
        const t0 = performance.now();
        const c = buildStepConstraints(gwi);
        state.rulesDirty = false;
        const hold = state.baseSquad
          ? evaluateHoldPlan(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.useBench, state.sellPrices)
          : null;

        const fmtKeptPrefix = (fromStep, preMoves, preChip) => {
          if (fromStep <= 0) return '';
          const kSpan = fromStep === 1
            ? `GW${GW_LIST[gwi[0]]}`
            : `GW${GW_LIST[gwi[0]]}–GW${GW_LIST[gwi[fromStep - 1]]}`;
          const parts = [];
          if (preChip) parts.push(`${preChip.type === 'freehit' ? 'FH' : 'WC'} GW${GW_LIST[preChip.gwIdx]}`);
          if (preMoves > 0) parts.push(`${preMoves} move${preMoves === 1 ? '' : 's'}`);
          const detail = parts.length ? ` (${parts.join(' + ')})` : ' (Roll)';
          return `Kept <b>${kSpan}</b>${detail} · `;
        };

        if (state.mode === 'wildcard') {
          const wcStep = Math.min(state.wcStep, gwi.length - 1);
          const res = optimizeFromStep(pool, state.baseSquad, state.bankTenths, state.ft, gwi, {
            mode: 'wildcard',
            fromStep: reqFromStep,
            wcStep,
            prefixMoves: state.planMoves,
            prefixPending: state.pendingOut,
            budgetTenths: (!state.baseSquad || (wcStep === Math.min(reqFromStep, wcStep) && state.budgetEdited)) ? state.budgetTenths : null,
            lockByStep: c.lockByStep,
            banByStep: c.banByStep,
            sellPrices: state.sellPrices,
            maxTotalHits: state.maxHits,
            rollBias: state.rollBias,
            maxPerGw: 3,
            useBench: state.useBench,
          });
          if (res.error === 'open_slots_in_prefix') {
            setStatus(`Fill or restore the open slot in <b>GW${GW_LIST[res.errorGwIdx]}</b> before optimizing from <b>GW${GW_LIST[gwi[res.fromStep]]}</b>.`, 'err');
            return;
          }
          const best = res.plan;
          if (!best) {
            setStatus('Could not find a valid 15-man Wildcard squad within that budget and your lock/ban constraints.', 'err');
            return;
          }
          state.lastOptimizeFromStep = res.fromStep;
          state.activeChip = best.chip ? { ...best.chip, squad: [...best.chip.squad] } : null;
          seedMovesFromPlan(best);
          const custom = state.baseSquad
            ? evaluateTransferLedger(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.planMoves, state.useBench, 4, null, state.sellPrices, state.activeChip)
            : best;
          const plans = { ...(state.baseSquad ? { custom } : {}), best };
          if (best.wcHoldPlan && state.baseSquad && gwi.length > 1) plans.wcHold = best.wcHoldPlan;
          if (hold) plans.hold = hold;
          state.plans = plans;
          state.activePlanKey = state.baseSquad ? 'custom' : 'best';
          state.selectedStep = best.chip ? best.chip.step : res.fromStep;
          const ms = Math.round(performance.now() - t0);
          const wcGwNum = GW_LIST[gwi[wcStep]];
          const keptTxt = fmtKeptPrefix(res.fromStep, res.prefixTransfers, null);
          if (best.unmetConstraints && best.unmetConstraints.length > 0) {
            const desc = best.unmetConstraints.slice(0, 3).map(u => {
              const p = pool.get(u.fpl_id);
              return `${u.type === 'lock' ? 'Lock' : 'Ban'} <b>${esc(p ? p.web_name : u.fpl_id)}</b> in GW${GW_LIST[u.gwIdx]}`;
            }).join(', ');
            setStatus(`${keptTxt}Built GW${wcGwNum} Wildcard, but could not satisfy all rules (${desc}).`, 'err');
          } else if (hold) {
            const gain = custom.totalEff - hold.totalEff;
            const mvTxt = custom.totalTransfers > 0 ? ` + <b>${custom.totalTransfers}</b> transfer${custom.totalTransfers === 1 ? '' : 's'}` : '';
            setStatus(
              `${keptTxt}Optimized <b>GW${wcGwNum} Wildcard</b>${mvTxt} in ${ms}ms · <b>${custom.totalEff.toFixed(1)} pts</b> (<b>${gain >= 0 ? '+' : ''}${gain.toFixed(1)}</b> vs hold · <b>${custom.ftEnd} FT</b> left).`,
              'ok'
            );
          } else {
            setStatus(`Built optimal ${state.horizon}-GW Wildcard (£${(best.chip.cost / 10).toFixed(1)}m) in ${ms}ms.`, 'ok');
          }
          renderWorkspace();
          return;
        }

        if (state.mode === 'freehit') {
          const fhIdx = Math.min(state.startGwIdx + state.fhStep, GW_LIST.length - 1);
          const fhGwi = (!state.baseSquad) ? [fhIdx] : gwi;
          const fhStep = (!state.baseSquad) ? 0 : Math.min(state.fhStep, gwi.length - 1);
          const fhConstraints = (!state.baseSquad) ? buildStepConstraints(fhGwi) : c;
          const res = optimizeFromStep(pool, state.baseSquad, state.bankTenths, state.ft, fhGwi, {
            mode: 'freehit',
            fromStep: reqFromStep,
            fhStep,
            prefixMoves: state.planMoves,
            prefixPending: state.pendingOut,
            budgetTenths: (!state.baseSquad || (fhStep === Math.min(reqFromStep, fhStep) && state.budgetEdited)) ? state.budgetTenths : null,
            lockByStep: fhConstraints.lockByStep,
            banByStep: fhConstraints.banByStep,
            sellPrices: state.sellPrices,
            maxTotalHits: state.maxHits,
            rollBias: state.rollBias,
            maxPerGw: 3,
            useBench: state.useBench,
          });
          if (res.error === 'open_slots_in_prefix') {
            setStatus(`Fill or restore the open slot in <b>GW${GW_LIST[res.errorGwIdx]}</b> before optimizing from <b>GW${GW_LIST[gwi[res.fromStep]]}</b>.`, 'err');
            return;
          }
          const best = res.plan;
          if (!best) {
            setStatus('Could not find a valid 15-man Free Hit squad within that budget and your lock/ban constraints.', 'err');
            return;
          }
          state.lastOptimizeFromStep = res.fromStep;
          state.activeChip = best.chip ? { ...best.chip, squad: [...best.chip.squad] } : null;
          seedMovesFromPlan(best);
          const custom = state.baseSquad
            ? evaluateTransferLedger(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.planMoves, state.useBench, 4, null, state.sellPrices, state.activeChip)
            : best;
          const plans = { ...(state.baseSquad ? { custom } : {}), best };
          if (hold) plans.hold = hold;
          state.plans = plans;
          state.activePlanKey = state.baseSquad ? 'custom' : 'best';
          state.selectedStep = best.chip ? best.chip.step : res.fromStep;
          const ms = Math.round(performance.now() - t0);
          const fhGwNum = GW_LIST[best.chip ? best.chip.gwIdx : fhGwi[0]];
          const keptTxt = fmtKeptPrefix(res.fromStep, res.prefixTransfers, null);
          if (best.unmetConstraints && best.unmetConstraints.length > 0) {
            const desc = best.unmetConstraints.slice(0, 3).map(u => {
              const p = pool.get(u.fpl_id);
              return `${u.type === 'lock' ? 'Lock' : 'Ban'} <b>${esc(p ? p.web_name : u.fpl_id)}</b> in GW${GW_LIST[u.gwIdx]}`;
            }).join(', ');
            setStatus(`${keptTxt}Built GW${fhGwNum} Free Hit, but could not satisfy all rules (${desc}).`, 'err');
          } else if (hold) {
            const gain = custom.totalEff - hold.totalEff;
            const mvTxt = custom.totalTransfers > 0 ? ` + <b>${custom.totalTransfers}</b> transfer${custom.totalTransfers === 1 ? '' : 's'}` : '';
            setStatus(
              `${keptTxt}Optimized <b>GW${fhGwNum} Free Hit</b> (reverts GW${fhGwNum + 1})${mvTxt} in ${ms}ms · <b>${custom.totalEff.toFixed(1)} pts</b> (<b>${gain >= 0 ? '+' : ''}${gain.toFixed(1)}</b> vs hold · <b>${custom.ftEnd} FT</b> left).`,
              'ok'
            );
          } else {
            setStatus(`Built optimal <b>GW${fhGwNum} Free Hit</b> (£${(best.chip.cost / 10).toFixed(1)}m · ${best.totalXiCap.toFixed(1)} XI+C) in ${ms}ms.`, 'ok');
          }
          renderWorkspace();
          return;
        }

        // Standard Transfer Plan (keeps prior steps 0..reqFromStep-1 fixed verbatim!)
        const res = optimizeFromStep(pool, state.baseSquad, state.bankTenths, state.ft, gwi, {
          mode: 'transfers',
          fromStep: reqFromStep,
          prefixMoves: state.planMoves,
          prefixPending: state.pendingOut,
          prefixChip: state.activeChip,
          lockByStep: c.lockByStep,
          banByStep: c.banByStep,
          sellPrices: state.sellPrices,
          maxTotalHits: state.maxHits,
          rollBias: state.rollBias,
          maxPerGw: 3,
          useBench: state.useBench,
        });
        if (res.error === 'open_slots_in_prefix') {
          setStatus(`Fill or restore the open slot in <b>GW${GW_LIST[res.errorGwIdx]}</b> before optimizing from <b>GW${GW_LIST[gwi[res.fromStep]]}</b>.`, 'err');
          return;
        }
        const best = res.plan;
        state.lastOptimizeFromStep = res.fromStep;
        state.activeChip = res.prefixChip ? { ...res.prefixChip, squad: [...res.prefixChip.squad] } : null;
        seedMovesFromPlan(best);
        const custom = evaluateTransferLedger(pool, state.baseSquad, state.bankTenths, state.ft, gwi, state.planMoves, state.useBench, 4, null, state.sellPrices, state.activeChip);
        const plans = { custom, best, hold };
        if (best && (best.suffixHits ?? best.totalHits) > 0 && state.maxHits > 0) {
          const noHitRes = optimizeFromStep(pool, state.baseSquad, state.bankTenths, state.ft, gwi, {
            mode: 'transfers',
            fromStep: res.fromStep,
            prefixMoves: state.planMoves,
            prefixPending: state.pendingOut,
            prefixChip: state.activeChip,
            lockByStep: c.lockByStep,
            banByStep: c.banByStep,
            sellPrices: state.sellPrices,
            maxTotalHits: 0,
            rollBias: state.rollBias,
            maxPerGw: 3,
            useBench: state.useBench,
          });
          if (noHitRes.plan && (!noHitRes.plan.unmetConstraints || noHitRes.plan.unmetConstraints.length === 0)) {
            plans.noHit = noHitRes.plan;
          }
        }
        state.plans = plans;
        state.activePlanKey = 'custom';
        state.selectedStep = res.fromStep;
        const ms = Math.round(performance.now() - t0);
        const gain = custom.totalEff - hold.totalEff;
        const tags = [];
        if (state.rules.size > 0) tags.push(`${state.rules.size} rule${state.rules.size === 1 ? '' : 's'}`);
        if (state.rollBias > 0) tags.push(`Roll Bias: ${ROLL_LABELS[state.rollBias] || state.rollBias}`);
        const tagStr = tags.length ? ` (${tags.join(' · ')})` : '';
        const keptTxt = fmtKeptPrefix(res.fromStep, res.prefixTransfers, res.prefixChip);
        if (best && best.unmetConstraints && best.unmetConstraints.length > 0) {
          const desc = best.unmetConstraints.slice(0, 3).map(u => {
            const p = pool.get(u.fpl_id);
            return `${u.type === 'lock' ? 'Lock' : 'Ban'} <b>${esc(p ? p.web_name : u.fpl_id)}</b> in GW${GW_LIST[u.gwIdx]}`;
          }).join(', ');
          const extra = best.unmetConstraints.length > 3 ? ` (+${best.unmetConstraints.length - 3} more)` : '';
          setStatus(
            `${keptTxt}Could not satisfy all rules (${desc}${extra}) — try enabling <b>Allow -4</b> in Options, checking club/position limits, or relaxing a rule.`,
            'err'
          );
        } else {
          const sufLen = gwi.length - res.fromStep;
          const span = sufLen === 1
            ? `GW${GW_LIST[gwi[res.fromStep]]}`
            : `GW${GW_LIST[gwi[res.fromStep]]}–GW${GW_LIST[gwi[gwi.length - 1]]}`;
          setStatus(
            `${keptTxt}Optimized <b>${span}</b>${tagStr} in ${ms}ms · <b>${custom.totalTransfers}</b> transfer${custom.totalTransfers === 1 ? '' : 's'}, <b>${custom.totalHits}</b> hit${custom.totalHits === 1 ? '' : 's'}, <b>${custom.ftEnd} FT</b> left (<b>${gain >= 0 ? '+' : ''}${gain.toFixed(1)}</b> net pts vs hold).`,
            'ok'
          );
        }
        renderWorkspace();
      } finally {
        btn.disabled = false;
        updateControls();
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
    updateControls();

    const hold = state.plans.hold || plan;
    const h = plan.weeks.length;
    const gwSpan = h === 1 ? `GW${GW_LIST[plan.weeks[0].gwIdx]}` : `GW${GW_LIST[plan.weeks[0].gwIdx]}–GW${GW_LIST[plan.weeks[h - 1].gwIdx]}`;
    const diff = plan.totalEff - hold.totalEff;

    const showKpis = plan.totalTransfers > 0 || (plan.totalOpen || 0) > 0 || Boolean(plan.chip) || Boolean(state.plans.best);
    const holdStrip = document.getElementById('holdStrip');
    const kpiStrip = document.getElementById('optKpis');

    if (!showKpis) {
      holdStrip.hidden = false;
      kpiStrip.hidden = true;
      const sellVal = (squadCost(plan.squad, pool, state.sellPrices) / 10).toFixed(1);
      const mktVal = (squadCost(plan.squad, pool) / 10).toFixed(1);
      const sqLbl = state.sellPrices.size > 0 && sellVal !== mktVal
        ? `Sell £${sellVal}m (TV £${mktVal}m)`
        : `Squad £${mktVal}m`;
      holdStrip.innerHTML = `
        <div class="hs-main">
          <span class="hs-label">${h}-GW Total (Hold)</span>
          <span class="hs-val">${plan.totalEff.toFixed(1)} pts</span>
          <span class="hs-sub">${(plan.totalEff / h).toFixed(1)} / GW · ${gwSpan}</span>
        </div>
        <span class="hs-sub">${sqLbl} + Bank £${(plan.bankEnd / 10).toFixed(1)}m · Hover any player to remove (×) or drag from All Players</span>
      `;
    } else {
      holdStrip.hidden = true;
      kpiStrip.hidden = false;
      const gainCls = diff > 0.05 ? 'gain' : (diff < -0.05 ? 'loss' : '');
      const openTxt = plan.totalOpen ? ` · ${plan.totalOpen} open slot${plan.totalOpen === 1 ? '' : 's'}` : '';
      const endFt = plan.ftEnd ?? plan.weeks[plan.weeks.length - 1]?.ftAfter ?? 1;
      const chipTag = plan.chip
        ? `${plan.chip.type === 'freehit' ? 'FH' : 'WC'} GW${GW_LIST[plan.chip.gwIdx]}`
        : '';
      const title1 = plan.chip
        ? `${plan.chip.type === 'freehit' ? 'Free Hit' : 'Wildcard'} Plan Total`
        : 'Total Plan Points';
      const title2 = plan.chip ? 'Gain vs Hold' : 'Gain From Transfers';
      const card3Main = chipTag
        ? (plan.totalTransfers > 0 ? `${chipTag} + ${plan.totalTransfers}` : chipTag)
        : `${plan.totalTransfers} move${plan.totalTransfers === 1 ? '' : 's'}`;
      const card3Sub = !state.baseSquad && plan.chip
        ? `£${(plan.chip.cost / 10).toFixed(1)}m spent · £${(plan.bankEnd / 10).toFixed(1)}m left`
        : `${plan.totalHits} hit${plan.totalHits === 1 ? '' : 's'} · ${endFt} FT${endFt === 1 ? '' : 's'} &amp; £${(plan.bankEnd / 10).toFixed(1)}m left${openTxt}`;
      kpiStrip.innerHTML = [
        `<div class="opt-kpi gold"><span>${title1}</span><strong>${plan.totalEff.toFixed(1)}</strong><small>${state.plans.hold ? `vs ${hold.totalEff.toFixed(1)} hold · ${gwSpan}` : `£${((plan.chip ? plan.chip.cost : plan.cost) / 10).toFixed(1)}m spent · ${gwSpan}`}</small></div>`,
        `<div class="opt-kpi ${gainCls}"><span>${title2}</span><strong>${state.plans.hold ? ((diff >= 0 ? '+' : '') + diff.toFixed(1) + ' pts') : '—'}</strong><small>${state.plans.hold ? `${(diff / h >= 0 ? '+' : '') + (diff / h).toFixed(2)} pts / GW${plan.totalHits ? ` (incl. −${plan.totalHits * 4} hits)` : ''}` : 'Load your squad to compare'}</small></div>`,
        `<div class="opt-kpi"><span>${chipTag ? 'Chip &amp; End FTs' : 'Transfers &amp; End FTs'}</span><strong>${card3Main}</strong><small>${card3Sub}</small></div>`,
      ].join('');
    }

    const samePlan = (a, b) => {
      if (!a || !b || a.weeks.length !== b.weeks.length) return false;
      if ((a.totalOpen || 0) !== (b.totalOpen || 0)) return false;
      const ac = a.chip ? `${a.chip.type}:${a.chip.step}:${a.chip.squad.join(',')}` : '';
      const bc = b.chip ? `${b.chip.type}:${b.chip.step}:${b.chip.squad.join(',')}` : '';
      if (ac !== bc) return false;
      return a.weeks.every((w, i) => JSON.stringify(w.moves) === JSON.stringify(b.weeks[i].moves));
    };
    const hasOptimizer = Boolean(state.plans.best);
    const hasActivity = state.plans.custom && (state.plans.custom.totalTransfers > 0 || (state.plans.custom.totalOpen || 0) > 0 || Boolean(state.plans.custom.chip));
    const bar = document.getElementById('planBar');
    bar.hidden = !hasOptimizer && !hasActivity;

    const chipDefs = [];
    if (state.plans.custom) {
      const cm = state.plans.custom.totalTransfers;
      const co = state.plans.custom.totalOpen || 0;
      const cTag = state.plans.custom.chip
        ? `${state.plans.custom.chip.type === 'freehit' ? 'FH' : 'WC'} GW${GW_LIST[state.plans.custom.chip.gwIdx]}${cm ? ` + ${cm}` : ''}`
        : `${cm} move${cm === 1 ? '' : 's'}`;
      chipDefs.push(['custom', `My Plan (${cTag}${co ? `, ${co} open` : ''})`]);
    }
    if (state.plans.best && (!state.plans.custom || !samePlan(state.plans.custom, state.plans.best))) {
      const bLbl = state.plans.best.chip
        ? `Restore ${state.plans.best.chip.type === 'freehit' ? 'Free Hit' : 'Wildcard'} (${state.plans.best.totalEff.toFixed(1)})`
        : `Restore Optimized (${state.plans.best.totalTransfers} moves)`;
      chipDefs.push(['best', bLbl]);
    }
    if (state.plans.wcHold && !samePlan(state.plans.custom, state.plans.wcHold)) {
      chipDefs.push(['wcHold', `WC Hold Only (${state.plans.wcHold.totalEff.toFixed(1)})`]);
    }
    if (state.plans.noHit && !samePlan(state.plans.custom, state.plans.noHit)) {
      chipDefs.push(['noHit', `No-Hit (${state.plans.noHit.totalTransfers} moves)`]);
    }
    if (state.plans.hold && (hasOptimizer || hasActivity)) {
      chipDefs.push(['hold', `Hold (${state.plans.hold.totalEff.toFixed(1)})`]);
    }
    document.getElementById('planChips').innerHTML = chipDefs.map(([k, lbl]) =>
      `<button type="button" class="chip ${k === state.activePlanKey ? 'on' : ''}" data-plan="${k}">${esc(lbl)}</button>`
    ).join('');
    document.getElementById('btnCancelAll').hidden = !hasActivity;
    document.getElementById('btnCancelAll').textContent = state.activeChip ? 'Reset Chip & Transfers' : 'Cancel All Transfers';

    // Week Timeline
    if (state.selectedStep >= plan.weeks.length) state.selectedStep = 0;
    const editableMoves = state.baseSquad != null;
    document.getElementById('planTimeline').innerHTML = plan.weeks.map((wk, idx) => {
      const gwNum = GW_LIST[wk.gwIdx];
      const holdWk = hold.weeks[idx];
      const wkDiff = holdWk ? (wk.netEff - holdWk.netEff) : 0;
      const deltaBadge = Math.abs(wkDiff) >= 0.05
        ? `<span class="wk-delta ${wkDiff > 0 ? 'pos' : 'neg'}">${wkDiff > 0 ? '+' : ''}${wkDiff.toFixed(1)}</span>`
        : '';
      const capName = wk.eval.captain ? wk.eval.captain.web_name : '—';
      let movesHtml = '';
      if (wk.chip === 'wildcard') {
        movesHtml = `<div class="gw-roll"><span class="chip-badge wc">Wildcard</span> · keeps ${wk.ftAfter} FT</div>`;
      } else if (wk.chip === 'freehit') {
        movesHtml = `<div class="gw-roll"><span class="chip-badge fh">Free Hit</span> · reverts GW${gwNum + 1}</div>`;
      } else {
        const movePills = (wk.moves || []).map((mv, mi) => {
          const outP = pool.get(mv.outId), inP = pool.get(mv.inId);
          const isHit = (mi + 1) > wk.ftBefore;
          const xBtn = editableMoves
            ? `<button type="button" class="gw-move-x" data-cancel-step="${idx}" data-cancel-idx="${mi}" title="Cancel transfer">×</button>`
            : '';
          return `<div class="gw-move"><span class="gw-move-txt"><span class="out">${esc(outP.web_name)}</span> → <span class="in">${esc(inP.web_name)}</span></span><span class="tag ${isHit ? 'hit' : 'ft'}">${isHit ? '-4' : 'FT'}</span>${xBtn}</div>`;
        });
        const openPills = (wk.openSlots || []).map(os => {
          const xBtn = editableMoves
            ? `<button type="button" class="gw-move-x" data-undo-open-step="${idx}" data-undo-open-id="${os.outId}" title="Restore ${esc(os.web_name)}">↩</button>`
            : '';
          return `<div class="gw-move pending"><span class="gw-move-txt"><span class="out">${esc(os.web_name)}</span> → <span class="open-lbl">+ Add ${os.position}</span></span>${xBtn}</div>`;
        });
        const combined = [...movePills, ...openPills];
        movesHtml = combined.length
          ? combined.join('')
          : `<div class="gw-roll">${plan.mode === 'hold' ? 'No transfers' : `Roll → ${wk.ftAfter} FT`}</div>`;
      }
      const gwRuleTags = [];
      if (state.rules.size > 0) {
        for (const [fid, rule] of state.rules.entries()) {
          if (!ruleAppliesToGw(rule, gwNum)) continue;
          const rp = pool.get(fid);
          if (!rp) continue;
          gwRuleTags.push(`<span class="gw-rule-tag ${rule.type}">${rule.type === 'lock' ? LOCK_SVG : BAN_SVG}${esc(rp.web_name)}</span>`);
        }
      }
      const rulesRowHtml = gwRuleTags.length
        ? `<div class="gw-rules">${gwRuleTags.slice(0, 3).join('')}${gwRuleTags.length > 3 ? `<span class="gw-rule-tag lock">+${gwRuleTags.length - 3}</span>` : ''}</div>`
        : '';
      const cardCls = ['gw-card', idx === state.selectedStep ? 'active' : '', wk.chip === 'wildcard' ? 'is-wc' : '', wk.chip === 'freehit' ? 'is-fh' : ''].filter(Boolean).join(' ');
      const keptBadge = (editableMoves && state.selectedStep > 0 && idx < state.selectedStep)
        ? `<span class="kept-badge" title="Kept as planned when optimizing from GW${GW_LIST[plan.weeks[state.selectedStep].gwIdx]}">Kept</span>`
        : '';
      return `<div class="${cardCls}" data-step="${idx}" role="button" tabindex="0">
        <div class="gw-card-head"><b>GW${gwNum}${keptBadge}</b><span class="gw-card-score"><span class="gw-card-pts">${wk.netXiCap.toFixed(1)}</span>${deltaBadge}</span></div>
        <div class="gw-card-cap">C · <strong>${esc(capName)}</strong></div>
        ${movesHtml}
        ${rulesRowHtml}
      </div>`;
    }).join('');

    renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  }

  function renderPitchAndInspector(plan, wk, holdWk) {
    const gwNum = GW_LIST[wk.gwIdx];
    const ev = wk.eval;
    const step = state.selectedStep;
    const isChipWk = Boolean(wk.chip);
    const canEdit = state.baseSquad != null;
    const canRemoveOpen = state.baseSquad != null && !isChipWk;
    const newInMoveIdx = new Map();
    (wk.moves || []).forEach((m, mi) => newInMoveIdx.set(m.inId, mi));
    const openSlots = wk.openSlots || [];

    const wkDiff = holdWk ? (wk.netEff - holdWk.netEff) : 0;
    const gainSpan = Math.abs(wkDiff) >= 0.05
      ? ` <span class="${wkDiff > 0 ? 'pm-gain' : 'pm-loss'}">(${wkDiff > 0 ? '+' : ''}${wkDiff.toFixed(1)} vs hold)</span>`
      : '';

    const chipTitleBadge = wk.chip === 'wildcard'
      ? ' <span class="chip-badge wc">Wildcard</span>'
      : (wk.chip === 'freehit' ? ' <span class="chip-badge fh">Free Hit</span>' : '');
    document.getElementById('pitchTitle').innerHTML = `GW${gwNum} · ${ev.formation}${chipTitleBadge}`;
    document.getElementById('pitchMeta').innerHTML = `XI+C <b>${wk.netXiCap.toFixed(1)}</b>${gainSpan} · ITB <b>£${(wk.bankAfter / 10).toFixed(1)}m</b>`;

    const cardHtml = (p, isBench = false) => {
      const isCap = !isBench && ev.captain && p.fpl_id === ev.captain.fpl_id;
      const isVice = !isBench && ev.vice && p.fpl_id === ev.vice.fpl_id && !isCap;
      const pts = p.xpts[wk.gwIdx] * (isCap ? 2 : 1);
      const badge = isCap ? '<span class="fh-badge">C</span>' : (isVice ? '<span class="fh-badge vice">V</span>' : '');
      const flag = (p.status === 'i' || p.status === 's' || p.status === 'u' || p.chance === 0)
        ? `<span class="fh-flag" title="${esc(p.news || 'Unavailable')}">!</span>`
        : ((p.status === 'd' || (p.chance != null && p.chance < 100)) ? `<span class="fh-flag warn" title="${esc(p.news || (p.chance + '%'))}">?</span>` : '');
      const isNewIn = newInMoveIdx.has(p.fpl_id);
      const pRule = state.rules.get(p.fpl_id);
      const isLockedHere = Boolean(pRule && pRule.type === 'lock' && (!state.baseSquad || ruleAppliesToGw(pRule, gwNum)));
      const isBannedHere = Boolean(pRule && pRule.type === 'ban' && (!state.baseSquad || ruleAppliesToGw(pRule, gwNum)));
      const ruleBadge = isLockedHere
        ? `<span class="fh-rule-badge lock" title="Locked (${ruleScopeLabel(pRule.scope)})">${LOCK_SVG}</span>`
        : (isBannedHere ? `<span class="fh-rule-badge ban" title="Banned (${ruleScopeLabel(pRule.scope)})">${BAN_SVG}</span>` : '');
      const cls = [
        'fh-p',
        isNewIn ? 'new-in' : '',
        isLockedHere ? 'locked' : '',
        isBannedHere ? 'banned' : '',
      ].filter(Boolean).join(' ');
      const sellP = wkSellPriceT(wk, p.fpl_id) / 10;
      const buyP = wkPurchasePriceT(wk, p.fpl_id) / 10;
      const priceTip = state.sellPrices.has(p.fpl_id) && !(wk.soldOrig && wk.soldOrig.has(p.fpl_id))
        ? `Sell £${sellP.toFixed(1)}m (Buy £${buyP.toFixed(1)}m · Now £${p.price.toFixed(1)}m)`
        : `£${p.price.toFixed(1)}m`;
      const removeBtn = canRemoveOpen
        ? `<button type="button" class="fh-x" data-act="remove-out" data-fid="${p.fpl_id}" title="Remove ${esc(p.web_name)} (frees £${sellP.toFixed(1)}m sell)">×</button>`
        : '';
      const undoBtn = (canRemoveOpen && isNewIn)
        ? `<button type="button" class="fh-x undo" data-cancel-step="${step}" data-cancel-idx="${newInMoveIdx.get(p.fpl_id)}" title="Cancel incoming transfer">↩</button>`
        : '';
      return `<div class="${cls}" draggable="${canEdit ? 'true' : 'false'}" data-drop-slot="1" data-fid="${p.fpl_id}" data-pos="${p.position}" data-fotmob="${esc(p.fotmob_id || '')}" data-gw="${gwNum}" title="${esc(p.name)} (${esc(p.team_short)}) · ${priceTip}${p.news ? ' · ' + esc(p.news) : ''}">
        ${undoBtn}${removeBtn}
        <div class="fh-shirt">${shirtSvg(p.team_short, p.position === 'GK')}${badge}${flag}${ruleBadge}</div>
        <div class="fh-card-plate">
          <div class="fh-name">${esc(p.web_name)}</div>
          <div class="fh-fix">${esc(shortFixture(p.fixtures[wk.gwIdx]))}</div>
          <div class="fh-pts">${pts.toFixed(1)}</div>
        </div>
      </div>`;
    };

    const emptySlotHtml = (os) => {
      const focused = state.focusedOpenOutId === os.outId ? ' focused' : '';
      return `<div class="fh-p empty-slot${focused}" data-open-slot="1" data-open-out="${os.outId}" data-pos="${os.position}" title="Click to browse ${os.position}s or drag a ${os.position} here">
        <button type="button" class="fh-x undo" data-undo-open-step="${step}" data-undo-open-id="${os.outId}" title="Restore ${esc(os.web_name)}">↩</button>
        <div class="empty-plus">+</div>
        <div class="empty-lbl">Add ${os.position}</div>
        <div class="empty-sub">out: ${esc(os.web_name)}</div>
      </div>`;
    };

    // Place XI players + open slots (up to 11 on pitch; remaining open slots in bench)
    const byPos = { GK: [], DEF: [], MID: [], FWD: [] };
    for (const p of ev.xi) byPos[p.position].push(cardHtml(p, false));
    let pitchCount = ev.xi.length;
    const benchOpenSlots = [];
    for (const os of openSlots) {
      const canPutOnPitch = pitchCount < 11 && (os.position !== 'GK' || byPos.GK.length === 0) && byPos[os.position].length < POS_QUOTA[os.position];
      if (canPutOnPitch) {
        byPos[os.position].push(emptySlotHtml(os));
        pitchCount++;
      } else {
        benchOpenSlots.push(os);
      }
    }

    document.getElementById('pitchRows').innerHTML =
      '<div class="fh-lines"><i class="fh-box-top"></i><i class="fh-half"></i><i class="fh-circle"></i><i class="fh-box-bot"></i></div>' +
      POS_ORDER.map(pos => `<div class="fh-row">${byPos[pos].join('')}</div>`).join('');

    document.getElementById('benchTotal').textContent = `+${ev.benchAdd.toFixed(1)} autosub EV`;
    document.getElementById('pitchBench').innerHTML =
      ev.bench.map(p => cardHtml(p, true)).join('') + benchOpenSlots.map(os => emptySlotHtml(os)).join('');

    document.getElementById('pitchNote').innerHTML = isChipWk
      ? (wk.chip === 'freehit'
        ? `<b>Free Hit GW${gwNum}</b> — temporary 1-week squad (reverts in GW${gwNum + 1}). Drag from <b>All Players</b> to swap inside the FH, or Lock/Ban players and re-optimize.`
        : `<b>Wildcard GW${gwNum}</b> — permanent rebuild (transfers before &amp; after are also optimized). Drag from <b>All Players</b> to swap inside the WC, or Lock/Ban and re-optimize.`)
      : (canEdit
        ? (step > 0
          ? `Click <b>Optimize from GW${gwNum}</b> above to keep earlier moves as planned and optimize from GW${gwNum} onward — or hover any player (×) / drag from <b>All Players</b>.`
          : `Hover any player and click <b>×</b> to remove them &amp; free budget — click an empty <b>+ Add</b> slot or drag from <b>All Players</b>. Click any later GW card to optimize from that week onward.`)
        : 'Click any shirt to view its simulated points distribution.');

    // --- Right: Inspector ---
    document.getElementById('itabSquad').textContent = `My Squad (${wk.squad.length})`;
    document.getElementById('itabTop').textContent = `All Players`;
    document.querySelectorAll('#inspectorTabs .inspector-tab').forEach(b => {
      b.classList.toggle('on', b.dataset.itab === state.inspectorTab);
    });
    document.getElementById('topFilters').hidden = state.inspectorTab !== 'top';

    // Focus banner when filling an open slot
    const slotBanner = document.getElementById('slotBanner');
    const activeOpen = openSlots.find(o => o.outId === state.focusedOpenOutId) || (state.inspectorTab === 'top' && openSlots.length === 1 ? openSlots[0] : null);
    if (activeOpen && state.inspectorTab === 'top' && canEdit) {
      const maxAff = maxAffordableForOpenSlot(wk, activeOpen.outId);
      slotBanner.hidden = false;
      slotBanner.innerHTML = `<span>Adding <b>${activeOpen.position}</b> (sold ${esc(activeOpen.web_name)}) · Max <b>£${(maxAff / 10).toFixed(1)}m</b></span><button type="button" id="btnClearFocus">Done</button>`;
      document.getElementById('btnClearFocus').addEventListener('click', () => {
        state.focusedOpenOutId = null;
        state.topPos = '';
        syncSeg('topPosSeg', 'pos', '');
        renderWorkspace();
      });
    } else {
      slotBanner.hidden = true;
    }

    // Update sort pill labels with active arrow
    const arrow = state.topSortDir === 'desc' ? ' ↓' : ' ↑';
    const hLen = activeGwIndices().length;
    document.getElementById('topSortGwBtn').textContent = `GW${gwNum}` + (state.topSort === 'gw' ? arrow : '');
    document.getElementById('topSortHorBtn').textContent = `${hLen}W` + (state.topSort === 'horizon' ? arrow : '');
    document.getElementById('topSortPriceBtn').textContent = `£` + (state.topSort === 'price' ? arrow : '');
    document.getElementById('topSortValBtn').textContent = `Pts/£` + (state.topSort === 'value' ? arrow : '');
    syncSeg('topSortSeg', 'sort', state.topSort);
    document.getElementById('btnAffordable').classList.toggle('on', state.topOnlyAffordable);

    const sqSell = squadCost(wk.squad, pool, state.sellPrices, wk.soldOrig) / 10;
    const sqMkt = squadCost(wk.squad, pool) / 10;
    const sqValHtml = state.sellPrices.size > 0 && Math.abs(sqSell - sqMkt) >= 0.05
      ? `<span title="Market value £${sqMkt.toFixed(1)}m">Sell £${sqSell.toFixed(1)}m</span>`
      : `£${sqMkt.toFixed(1)}m`;
    document.getElementById('squadValueMeta').innerHTML = `${sqValHtml} · ITB <b>£${(wk.bankAfter / 10).toFixed(1)}m</b>`;

    if (state.inspectorTab === 'top') {
      renderAllPlayersTable(plan, wk, activeOpen);
    } else {
      document.getElementById('btnShowAllPlayers').hidden = true;
      renderSquadTable(plan, wk);
    }
  }

  function renderSquadTable(plan, wk) {
    const gwi = activeGwIndices();
    const gwNum = GW_LIST[wk.gwIdx];
    const step = state.selectedStep;
    const isChipWk = Boolean(wk.chip);
    const canEdit = state.baseSquad != null;
    const canRemoveOpen = state.baseSquad != null && !isChipWk;
    const newInMoveIdx = new Map();
    (wk.moves || []).forEach((m, mi) => newInMoveIdx.set(m.inId, mi));

    const sqPlayers = wk.squad.map(id => pool.get(id)).filter(Boolean);
    const posRank = { GK: 0, DEF: 1, MID: 2, FWD: 3 };
    sqPlayers.sort((a, b) => (posRank[a.position] - posRank[b.position]) || (b.xpts[wk.gwIdx] - a.xpts[wk.gwIdx]));

    const openRowsHtml = (wk.openSlots || []).map(os => {
      const rp = pool.get(os.outId);
      const rGw = rp ? (rp.xpts[wk.gwIdx] || 0).toFixed(1) : '0.0';
      return `
      <tr class="open-row" data-open-slot="1" data-open-out="${os.outId}" data-pos="${os.position}">
        <td><div class="p-cell"><span class="pos-tag ${os.position}">${os.position}</span><div><div class="p-name-main" style="color:var(--gold)">Empty ${os.position} Slot</div><div class="p-name-sub">Out: ${esc(os.web_name)} (${rGw} GW${gwNum})</div></div></div></td>
        <td class="price-col">+£${(os.price_t / 10).toFixed(1)}</td>
        <td class="empty">0.0</td>
        <td class="empty">0.0</td>
        <td><div class="act-btns has-active">
          <button type="button" class="act-btn apply-btn" data-act="focus-open" data-fid="${os.outId}">+ Add</button>
          <button type="button" class="act-btn" data-undo-open-step="${step}" data-undo-open-id="${os.outId}" title="Restore ${esc(os.web_name)}">↩</button>
        </div></td>
      </tr>
    `;
    }).join('');

    const rowsHtml = sqPlayers.map(p => {
      const gwVal = p.xpts[wk.gwIdx] || 0;
      const hTot = gwi.reduce((s, i) => s + (p.xpts[i] || 0), 0);
      const rule = state.rules.get(p.fpl_id);
      const lockHere = Boolean(rule && rule.type === 'lock' && (!state.baseSquad || ruleAppliesToGw(rule, gwNum)));
      const lockOther = Boolean(rule && rule.type === 'lock' && !lockHere);
      const banHere = Boolean(rule && rule.type === 'ban' && (!state.baseSquad || ruleAppliesToGw(rule, gwNum)));
      const banOther = Boolean(rule && rule.type === 'ban' && !banHere);
      const isNewIn = newInMoveIdx.has(p.fpl_id);
      const gwCell = p.fotmob_id
        ? `<button class="score" style="font-size:13px" data-player="${esc(p.fotmob_id)}" data-scope="gw:${gwNum}">${gwVal.toFixed(1)}</button>`
        : `<span class="empty">${gwVal.toFixed(1)}</span>`;
      const lockTitle = lockHere ? `Locked (${ruleScopeLabel(rule.scope)}) — click to unlock` : (lockOther ? `Locked in ${ruleScopeLabel(rule.scope)} — click to also lock GW${gwNum}` : `Lock ${p.web_name} in optimizer`);
      const banTitle = banHere ? `Banned (${ruleScopeLabel(rule.scope)}) — click to unban` : (banOther ? `Banned in ${ruleScopeLabel(rule.scope)} — click to also ban GW${gwNum}` : `Ban ${p.web_name} in optimizer (force sell)`);
      const sellT = wkSellPriceT(wk, p.fpl_id);
      const buyT = wkPurchasePriceT(wk, p.fpl_id);
      const hasOrigPrice = state.sellPrices.has(p.fpl_id) && !(wk.soldOrig && wk.soldOrig.has(p.fpl_id));
      const sellStr = (sellT / 10).toFixed(1);
      const buyStr = (buyT / 10).toFixed(1);
      const nowStr = p.price.toFixed(1);
      const priceSub = hasOrigPrice && (buyT !== p.price_t || sellT !== p.price_t)
        ? `<span class="price-sub">B ${buyStr} · N ${nowStr}</span>`
        : '';
      const priceTip = hasOrigPrice
        ? `Sell £${sellStr}m · Buy £${buyStr}m · Now £${nowStr}m`
        : `Current price £${nowStr}m`;
      const actions = `<div class="act-btns ${lockHere || banHere || isNewIn ? 'has-active' : ''}">
        ${canRemoveOpen && isNewIn ? `<button type="button" class="act-btn icon-btn sell-on" data-cancel-step="${step}" data-cancel-idx="${newInMoveIdx.get(p.fpl_id)}" title="Cancel transfer">↩</button>` : ''}
        <button type="button" class="act-btn icon-btn ${lockHere ? 'lock-on' : (lockOther ? 'lock-other' : '')}" data-act="lock" data-fid="${p.fpl_id}" title="${esc(lockTitle)}" aria-label="${esc(lockTitle)}">${LOCK_SVG}</button>
        <button type="button" class="act-btn icon-btn ${banHere ? 'ban-on' : (banOther ? 'ban-other' : '')}" data-act="ban" data-fid="${p.fpl_id}" title="${esc(banTitle)}" aria-label="${esc(banTitle)}">${BAN_SVG}</button>
        ${canRemoveOpen ? `<button type="button" class="act-btn icon-btn" data-act="remove-out" data-fid="${p.fpl_id}" title="Remove player (frees £${sellStr}m sell)" aria-label="Remove ${esc(p.web_name)}">×</button>` : ''}
      </div>`;
      const rowCls = lockHere ? 'is-locked' : (banHere ? 'is-banned' : '');
      return `<tr class="${rowCls}" draggable="${canEdit ? 'true' : 'false'}" data-drop-slot="1" data-fid="${p.fpl_id}" data-pos="${p.position}">
        <td><div class="p-cell"><span class="pos-tag ${p.position}">${p.position}</span><div><div class="p-name-main">${esc(p.web_name)}</div><div class="p-name-sub">${esc(p.team_short)} · ${esc(shortFixture(p.fixtures[wk.gwIdx]))}</div></div></div></td>
        <td class="price-col" title="${esc(priceTip)}">£${sellStr}${priceSub}</td>
        <td>${gwCell}</td>
        <td style="color:var(--gold);font-weight:700;font-family:var(--font-mono)">${hTot.toFixed(1)}</td>
        <td>${actions}</td>
      </tr>`;
    }).join('');
    const priceHdr = state.sellPrices.size > 0 ? '<th title="FPL selling price (with Buy / Now price below)">Sell £</th>' : '<th>£</th>';
    document.getElementById('squadTable').innerHTML =
      `<thead><tr><th>GW${gwNum} Squad</th>${priceHdr}<th class="cur-gw">GW${gwNum} Pts</th><th>${gwi.length}W Pts</th><th>Actions</th></tr></thead><tbody>${openRowsHtml}${rowsHtml}</tbody>`;
    document.getElementById('inspectorNote').innerHTML =
      `Click <b>Lock</b> to keep a player, <b>Ban</b> to force-sell them in Optimize, or <b>×</b> to remove them manually. Switch to <b>All Players</b> to lock future targets (e.g. pick GW${GW_LIST[gwi[1] ?? gwi[0]]} &amp; Lock).`;
  }

  function renderAllPlayersTable(plan, wk, activeOpen) {
    const gwi = activeGwIndices();
    const gwNum = GW_LIST[wk.gwIdx];
    const ownedSet = new Set(wk.squad);
    const openSlots = wk.openSlots || [];
    const canEdit = state.baseSquad != null;
    const q = state.topQuery.trim().toLowerCase();

    // Compute max affordable ceiling for the 'Affordable' filter
    let maxAffByPos = null;
    if (state.topOnlyAffordable && canEdit) {
      maxAffByPos = { GK: 0, DEF: 0, MID: 0, FWD: 0 };
      if (activeOpen) {
        maxAffByPos[activeOpen.position] = maxAffordableForOpenSlot(wk, activeOpen.outId);
      } else {
        for (const os of openSlots) {
          maxAffByPos[os.position] = Math.max(maxAffByPos[os.position], maxAffordableForOpenSlot(wk, os.outId));
        }
        const minP = pool._fast.minPriceByPos;
        let reserve = 0;
        for (const os of openSlots) reserve += (minP[os.position] || 40);
        for (const id of wk.squad) {
          const sp = pool.get(id);
          if (sp) maxAffByPos[sp.position] = Math.max(maxAffByPos[sp.position], wk.bankAfter + wkSellPriceT(wk, id) - reserve);
        }
      }
    }

    // INCLUDE ALL 691 PLAYERS (including 0-xPts & fpl_extras!)
    const allFiltered = [];
    for (const p of pool.values()) {
      if (state.topPos && p.position !== state.topPos) continue;
      if (q && !`${p.name} ${p.web_name} ${p.team} ${p.team_short}`.toLowerCase().includes(q)) continue;
      if (maxAffByPos && p.price_t > maxAffByPos[p.position]) continue;
      const gwPts = p.xpts[wk.gwIdx] || 0;
      let hTot = 0;
      for (let i = 0; i < gwi.length; i++) hTot += p.xpts[gwi[i]] || 0;
      const val = hTot / Math.max(p.price, 3.5);
      allFiltered.push({ p, gwPts, hTot, val });
    }

    const dir = state.topSortDir === 'asc' ? 1 : -1;
    allFiltered.sort((a, b) => {
      let d = 0;
      if (state.topSort === 'gw') d = (a.gwPts - b.gwPts) || (a.hTot - b.hTot);
      else if (state.topSort === 'horizon') d = (a.hTot - b.hTot) || (a.gwPts - b.gwPts);
      else if (state.topSort === 'price') d = (a.p.price_t - b.p.price_t) || (a.hTot - b.hTot);
      else d = (a.val - b.val) || (a.hTot - b.hTot);
      return d !== 0 ? d * dir : a.p.web_name.localeCompare(b.p.web_name);
    });

    const limit = (state.topShowAll || q.length > 0) ? allFiltered.length : 100;
    const shown = allFiltered.slice(0, limit);

    const rowsHtml = shown.map(({ p, gwPts, hTot, val }) => {
      const inWk = ownedSet.has(p.fpl_id);
      const rule = state.rules.get(p.fpl_id);
      const lockHere = Boolean(rule && rule.type === 'lock' && (!state.baseSquad || ruleAppliesToGw(rule, gwNum)));
      const lockOther = Boolean(rule && rule.type === 'lock' && !lockHere);
      const banHere = Boolean(rule && rule.type === 'ban' && (!state.baseSquad || ruleAppliesToGw(rule, gwNum)));
      const banOther = Boolean(rule && rule.type === 'ban' && !banHere);
      const canDrag = canEdit && !inWk;
      // Check if an open slot of this player's position exists (enables 1-click fill!)
      const matchingOpen = (activeOpen && activeOpen.position === p.position)
        ? activeOpen
        : openSlots.find(o => o.position === p.position);

      const lockTitle = lockHere
        ? `Locked (${ruleScopeLabel(rule.scope)}) — click to unlock`
        : (lockOther ? `Locked in ${ruleScopeLabel(rule.scope)} — click to also lock GW${gwNum}` : `Lock ${p.web_name} in GW${gwNum}`);
      const banTitle = banHere
        ? `Banned (${ruleScopeLabel(rule.scope)}) — click to unban`
        : (banOther ? `Banned in ${ruleScopeLabel(rule.scope)} — click to also ban GW${gwNum}` : `Ban ${p.web_name} from optimizer`);

      let primaryHtml = '';
      if (inWk) {
        primaryHtml = `<span class="owned-pill">Owned</span>`;
      } else if (canEdit) {
        if (matchingOpen) {
          const chk = checkFillOpenSlot(wk, matchingOpen.outId, p.fpl_id);
          const lbl = p.fpl_id === matchingOpen.outId ? '↩ Keep' : '+ Add';
          primaryHtml = `<button type="button" class="act-btn apply-btn" data-act="fill-open" data-open-out="${matchingOpen.outId}" data-fid="${p.fpl_id}" ${chk.ok || p.fpl_id === matchingOpen.outId ? '' : `disabled title="${esc(chk.reason)}"`}>${lbl}</button>`;
        } else {
          primaryHtml = `<button type="button" class="act-btn apply-btn" data-act="bring-in" data-fid="${p.fpl_id}">+ Add</button>`;
        }
      }
      const actionHtml = `<div class="act-btns has-active">
        <button type="button" class="act-btn icon-btn ${lockHere ? 'lock-on' : (lockOther ? 'lock-other' : '')}" data-act="lock" data-fid="${p.fpl_id}" title="${esc(lockTitle)}" aria-label="${esc(lockTitle)}">${LOCK_SVG}</button>
        <button type="button" class="act-btn icon-btn ${banHere ? 'ban-on' : (banOther ? 'ban-other' : '')}" data-act="ban" data-fid="${p.fpl_id}" title="${esc(banTitle)}" aria-label="${esc(banTitle)}">${BAN_SVG}</button>
        ${primaryHtml}
      </div>`;

      const gwCell = p.fotmob_id
        ? `<button class="score" style="font-size:13px" data-player="${esc(p.fotmob_id)}" data-scope="gw:${gwNum}">${gwPts.toFixed(1)}</button>`
        : `<span class="empty">${gwPts.toFixed(1)}</span>`;
      const valSub = state.topSort === 'value' ? `<div class="p-name-sub">${val.toFixed(2)}/£</div>` : '';
      const rowCls = [inWk ? 'is-owned' : '', lockHere ? 'is-locked' : '', banHere ? 'is-banned' : ''].filter(Boolean).join(' ');

      return `<tr class="${rowCls}" draggable="${canDrag ? 'true' : 'false'}" data-drag-top="1" data-fid="${p.fpl_id}" data-pos="${p.position}">
        <td><div class="p-cell">${canDrag ? '<span class="drag-grip" title="Drag onto pitch">⋮⋮</span>' : ''}<span class="pos-tag ${p.position}">${p.position}</span><div><div class="p-name-main">${esc(p.web_name)}</div><div class="p-name-sub">${esc(p.team_short)} · ${esc(shortFixture(p.fixtures[wk.gwIdx]))}</div></div></div></td>
        <td class="price-col">£${p.price.toFixed(1)}</td>
        <td>${gwCell}</td>
        <td style="color:var(--gold);font-weight:700;font-family:var(--font-mono)">${hTot.toFixed(1)}${valSub}</td>
        <td>${actionHtml}</td>
      </tr>`;
    }).join('') || `<tr><td colspan="5" class="no-results">No matching players</td></tr>`;

    const thArrow = col => state.topSort === col ? (state.topSortDir === 'desc' ? ' ↓' : ' ↑') : '';
    document.getElementById('squadTable').innerHTML =
      `<thead><tr>
        <th>Players (${allFiltered.length})</th>
        <th class="${state.topSort === 'price' ? 'cur-gw' : ''}"><button class="th-sort" data-th-sort="price">£${thArrow('price')}</button></th>
        <th class="${state.topSort === 'gw' ? 'cur-gw' : ''}"><button class="th-sort" data-th-sort="gw">GW${gwNum} Pts${thArrow('gw')}</button></th>
        <th class="${state.topSort === 'horizon' ? 'cur-gw' : ''}"><button class="th-sort" data-th-sort="horizon">${gwi.length}W Pts${thArrow('horizon')}</button></th>
        <th>Actions</th>
      </tr></thead><tbody>${rowsHtml}</tbody>`;

    const showMoreBtn = document.getElementById('btnShowAllPlayers');
    if (allFiltered.length > shown.length) {
      showMoreBtn.hidden = false;
      showMoreBtn.textContent = `Show all ${allFiltered.length} players (showing ${shown.length})`;
    } else {
      showMoreBtn.hidden = true;
    }

    document.getElementById('inspectorNote').innerHTML = canEdit
      ? `Select any GW card above, then click <b>Lock</b> to force a player into that GW (or <b>Ban</b> to exclude them) and hit <b>Optimize</b>. Or drag / click <b>+ Add</b> to plan manually.`
      : `Click <b>Lock</b> to require a player or <b>Ban</b> to exclude them from your Wildcard build.`;
  }

  function setTopSort(col) {
    if (state.topSort === col) {
      state.topSortDir = state.topSortDir === 'desc' ? 'asc' : 'desc';
    } else {
      state.topSort = col;
      state.topSortDir = (col === 'price') ? 'asc' : 'desc';
    }
    const plan = state.plans[state.activePlanKey];
    const hold = state.plans.hold || plan;
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  }

  // --- Drag & Drop Visuals & Handlers ---
  function clearDropVisuals() {
    document.querySelectorAll('.drop-valid,.drop-invalid,.drop-over,.drop-dim').forEach(el => {
      el.classList.remove('drop-valid', 'drop-invalid', 'drop-over', 'drop-dim');
    });
    document.querySelectorAll('.drop-hint').forEach(el => el.remove());
  }

  function highlightDropTargetsForTop(inId) {
    const plan = state.plans[state.activePlanKey];
    if (!plan) return;
    const wk = plan.weeks[state.selectedStep];
    const inP = pool.get(inId);
    if (!wk || !inP) return;

    // Highlight matching empty open slots first!
    document.querySelectorAll('[data-open-slot="1"]').forEach(el => {
      const outId = Number(el.dataset.openOut);
      if (el.dataset.pos !== inP.position) {
        el.classList.add('drop-dim');
        return;
      }
      const slot = (wk.openSlots || []).find(o => o.outId === outId);
      const chk = (inId === outId) ? { ok: true, nb: wk.bankAfter - (slot ? slot.price_t : inP.price_t) } : checkFillOpenSlot(wk, outId, inId);
      el.classList.add(chk.ok ? 'drop-valid' : 'drop-invalid');
      if (el.classList.contains('fh-p')) {
        const hint = document.createElement('span');
        hint.className = 'drop-hint' + (chk.ok ? '' : ' bad');
        hint.textContent = chk.ok ? `ITB £${(chk.nb / 10).toFixed(1)}m` : chk.reason;
        el.appendChild(hint);
      }
    });

    // And matching occupied squad slots
    document.querySelectorAll('[data-drop-slot="1"]').forEach(el => {
      const outId = Number(el.dataset.fid);
      const outP = pool.get(outId);
      if (!outP || outP.position !== inP.position) {
        el.classList.add('drop-dim');
        return;
      }
      const chk = checkMoveValidity(wk, outId, inId);
      el.classList.add(chk.ok ? 'drop-valid' : 'drop-invalid');
      if (el.classList.contains('fh-p')) {
        const hint = document.createElement('span');
        hint.className = 'drop-hint' + (chk.ok ? '' : ' bad');
        hint.textContent = chk.ok ? `ITB £${(chk.nb / 10).toFixed(1)}m` : chk.reason;
        el.appendChild(hint);
      }
    });
  }

  function highlightDropTargetsForSquad(outId) {
    const plan = state.plans[state.activePlanKey];
    if (!plan) return;
    const wk = plan.weeks[state.selectedStep];
    const outP = pool.get(outId);
    if (!wk || !outP) return;

    document.querySelectorAll('[data-drag-top="1"]').forEach(el => {
      const inId = Number(el.dataset.fid);
      const inP = pool.get(inId);
      if (!inP || inP.position !== outP.position) {
        el.classList.add('drop-dim');
        return;
      }
      const chk = checkMoveValidity(wk, outId, inId);
      el.classList.add(chk.ok ? 'drop-valid' : 'drop-dim');
    });
  }

  const ws = document.getElementById('optWorkspace');
  ws.addEventListener('dragstart', e => {
    const topRow = e.target.closest('tr[data-drag-top="1"][draggable="true"]');
    if (topRow) {
      const fid = Number(topRow.dataset.fid);
      state.dragPayload = { type: 'top', fid };
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', `top:${fid}`);
      highlightDropTargetsForTop(fid);
      return;
    }
    const sqEl = e.target.closest('[data-drop-slot="1"][draggable="true"]');
    if (sqEl) {
      const fid = Number(sqEl.dataset.fid);
      const outP = pool.get(fid);
      state.dragPayload = { type: 'squad', fid };
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', `squad:${fid}`);
      const fromPitch = sqEl.classList.contains('fh-p');
      if (fromPitch && outP && (state.inspectorTab !== 'top' || state.topPos !== outP.position)) {
        requestAnimationFrame(() => {
          if (!state.dragPayload || state.dragPayload.fid !== fid) return;
          const plan = state.plans[state.activePlanKey];
          if (!plan) return;
          state.inspectorTab = 'top';
          state.topPos = outP.position;
          syncSeg('topPosSeg', 'pos', state.topPos);
          document.querySelectorAll('#inspectorTabs .inspector-tab').forEach(b => b.classList.toggle('on', b.dataset.itab === 'top'));
          document.getElementById('topFilters').hidden = false;
          renderAllPlayersTable(plan, plan.weeks[state.selectedStep], null);
          highlightDropTargetsForSquad(fid);
        });
      } else {
        highlightDropTargetsForSquad(fid);
      }
    }
  });

  ws.addEventListener('dragover', e => {
    if (!state.dragPayload) return;
    if (state.dragPayload.type === 'top') {
      const target = e.target.closest('[data-open-slot="1"].drop-valid, [data-drop-slot="1"].drop-valid');
      if (target) {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'move';
        document.querySelectorAll('.drop-over').forEach(x => { if (x !== target) x.classList.remove('drop-over'); });
        target.classList.add('drop-over');
      }
    } else if (state.dragPayload.type === 'squad') {
      const target = e.target.closest('tr[data-drag-top="1"].drop-valid');
      if (target) {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'move';
        document.querySelectorAll('.drop-over').forEach(x => { if (x !== target) x.classList.remove('drop-over'); });
        target.classList.add('drop-over');
      }
    }
  });

  ws.addEventListener('dragleave', e => {
    const el = e.target.closest('.drop-over');
    if (el && !el.contains(e.relatedTarget)) el.classList.remove('drop-over');
  });

  ws.addEventListener('drop', e => {
    if (!state.dragPayload) return;
    if (state.dragPayload.type === 'top') {
      const openTarget = e.target.closest('[data-open-slot="1"].drop-valid');
      if (openTarget) {
        e.preventDefault();
        const outId = Number(openTarget.dataset.openOut);
        const inId = state.dragPayload.fid;
        state.dragPayload = null;
        clearDropVisuals();
        fillOpenSlot(state.selectedStep, outId, inId);
        return;
      }
      const target = e.target.closest('[data-drop-slot="1"].drop-valid');
      if (target) {
        e.preventDefault();
        const outId = Number(target.dataset.fid);
        const inId = state.dragPayload.fid;
        state.dragPayload = null;
        clearDropVisuals();
        scheduleTransfer(state.selectedStep, outId, inId);
      }
    } else if (state.dragPayload.type === 'squad') {
      const target = e.target.closest('tr[data-drag-top="1"].drop-valid');
      if (target) {
        e.preventDefault();
        const inId = Number(target.dataset.fid);
        const outId = state.dragPayload.fid;
        state.dragPayload = null;
        clearDropVisuals();
        scheduleTransfer(state.selectedStep, outId, inId);
      }
    }
  });

  ws.addEventListener('dragend', () => {
    state.dragPayload = null;
    clearDropVisuals();
  });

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
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const ids = (data.picks || []).map(x => Number(x.fpl_id)).filter(fid => pool.has(fid));
      if (ids.length !== 15) throw new Error(`Matched ${ids.length}/15 players from Team #${id}.`);

      state.teamMeta = data;
      state.baseSquad = ids;
      state.purchasePrices = new Map();
      state.sellPrices = new Map();
      state.acquiredGw = new Map();
      for (const pk of (data.picks || [])) {
        const fid = Number(pk.fpl_id);
        const rec = pool.get(fid);
        if (!rec) continue;
        if (pk.now_price != null && Number.isFinite(Number(pk.now_price)) && Number(pk.now_price) > 0) {
          const nowT = Math.round(Number(pk.now_price) * 10);
          rec.price = nowT / 10;
          rec.price_t = nowT;
          pool._fast.priceByIdx[rec.idx] = nowT;
        }
        if (pk.purchase_price != null && Number.isFinite(Number(pk.purchase_price))) {
          state.purchasePrices.set(fid, Math.round(Number(pk.purchase_price) * 10));
        }
        if (pk.selling_price != null && Number.isFinite(Number(pk.selling_price))) {
          state.sellPrices.set(fid, Math.round(Number(pk.selling_price) * 10));
        }
        if (pk.acquired_gw != null) state.acquiredGw.set(fid, Number(pk.acquired_gw));
      }
      state.bankTenths = Math.max(0, Math.round(Number(data.bank || 0) * 10));
      state.budgetTenths = squadCost(ids, pool, state.sellPrices) + state.bankTenths;
      state.budgetEdited = false;
      state.activeChip = null;
      state.ft = Math.max(0, Math.min(5, Number(data.estimated_ft || 1)));
      // Auto-select the first unplayed GW after picks_gw (e.g. GW19 once GW18 deadline passes!)
      const nextGwIdx = data.picks_gw != null ? GW_LIST.findIndex(gw => gw > Number(data.picks_gw)) : 0;
      state.startGwIdx = nextGwIdx >= 0 ? nextGwIdx : 0;
      state.horizon = Math.max(1, GW_LIST.length - state.startGwIdx);
      state.wcStep = 0;
      state.fhStep = 0;
      state.planMoves = Array.from({ length: GW_LIST.length }, () => []);
      state.pendingOut = Array.from({ length: GW_LIST.length }, () => []);
      state.focusedOpenOutId = null;
      state.plans = {};
      state.activePlanKey = 'custom';
      state.selectedStep = 0;
      state.lastOptimizeFromStep = 0;
      state.rules.clear();
      state.rulesDirty = false;

      document.getElementById('bankInput').value = (state.bankTenths / 10).toFixed(1);
      document.getElementById('budgetInput').value = (state.budgetTenths / 10).toFixed(1);
      document.getElementById('drawerBudgetInput').value = (state.budgetTenths / 10).toFixed(1);
      try { localStorage.setItem('fpl_team_id', id); } catch {}

      const sellSum = (squadCost(ids, pool, state.sellPrices) / 10).toFixed(1);
      const priceNote = state.sellPrices.size > 0 ? ` · Sell value £${sellSum}m` : '';
      const startNote = state.startGwIdx > 0 ? ` · Planning from <b>GW${GW_LIST[state.startGwIdx]}</b>` : '';
      setStatus(`Loaded <b>${esc(data.team_name)}</b> (GW${data.picks_gw} picks · ${state.ft} FT · £${(state.bankTenths / 10).toFixed(1)}m bank${priceNote}${startNote}).`, 'ok');
      rebuildLedgerPlans(false);
    } catch (err) {
      setStatus(esc(err.message || 'Could not load team.'), 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Load Team';
    }
  }

  // --- Bring-In Modal (only when clicking + Add while no open slot of that position exists) ---
  function openBringInModal(inId) {
    const plan = state.plans[state.activePlanKey];
    if (!plan) return;
    const wk = plan.weeks[state.selectedStep];
    const inP = pool.get(inId);
    const gwNum = GW_LIST[wk.gwIdx];
    const remGws = activeGwIndices().slice(state.selectedStep);
    const inRem = remGws.reduce((s, i) => s + (inP.xpts[i] || 0), 0);
    state.modalInId = inId;
    document.getElementById('swapTitle').textContent = `GW${gwNum}: Add ${inP.web_name} (${inP.team_short})`;
    document.getElementById('swapSubtitle').textContent = `${inP.position} · £${inP.price.toFixed(1)}m · ${inRem.toFixed(1)} pts remaining · Pick who to transfer out:`;
    document.getElementById('swapSearch').hidden = true;

    const remLbl = remGws.length === 1 ? `GW${GW_LIST[remGws[0]]}` : `${remGws.length}W`;
    const slots = wk.squad
      .map(id => pool.get(id))
      .filter(p => p && p.position === inP.position)
      .map(p => {
        const outRem = remGws.reduce((s, i) => s + (p.xpts[i] || 0), 0);
        const chk = checkMoveValidity(wk, p.fpl_id, inP.fpl_id);
        return { p, outRem, delta: inRem - outRem, chk };
      })
      .sort((a, b) => (Number(!a.chk.ok) - Number(!b.chk.ok)) || (b.delta - a.delta));

    document.getElementById('swapList').innerHTML = slots.map(({ p, outRem, delta, chk }) => {
      const sellP = (wkSellPriceT(wk, p.fpl_id) / 10).toFixed(1);
      const prTxt = sellP !== p.price.toFixed(1) ? `Sell £${sellP}m (Now £${p.price.toFixed(1)}m)` : `£${sellP}m`;
      const reason = chk.ok ? `ITB after: £${(chk.nb / 10).toFixed(1)}m` : chk.reason;
      return `<button type="button" class="swap-item" data-out="${p.fpl_id}" data-in="${inP.fpl_id}" ${chk.ok ? '' : 'disabled'}>
        <div><b>Sell ${esc(p.web_name)}</b> <span class="meta">${esc(p.team_short)} · ${prTxt} · ${outRem.toFixed(1)} pts · ${esc(reason)}</span></div>
        <div class="pts">${delta >= 0 ? '+' : ''}${delta.toFixed(1)}<span class="delta ${delta >= 0 ? 'pos' : 'neg'}">${remLbl} Δ</span></div>
      </button>`;
    }).join('');
    document.getElementById('swapModal').showModal();
  }

  // --- Event Wiring ---
  document.getElementById('btnLoadTeam').addEventListener('click', () => loadTeamById(document.getElementById('fplTeamId').value));
  document.getElementById('fplTeamId').addEventListener('keydown', e => { if (e.key === 'Enter') loadTeamById(e.target.value); });

  document.getElementById('btnLoadBest').addEventListener('click', () => {
    const btn = document.getElementById('btnLoadBest');
    btn.disabled = true;
    btn.textContent = 'building…';
    setTimeout(() => {
      try {
        const startIdx = state.startGwIdx;
        const wc = optimizeWildcard(pool, [startIdx], 1000, { useBench: state.useBench });
        if (!wc) return;
        state.teamMeta = null;
        state.baseSquad = [...wc.squad];
        state.purchasePrices = new Map();
        state.sellPrices = new Map();
        state.acquiredGw = new Map();
        state.bankTenths = 1000 - wc.cost;
        state.budgetTenths = 1000;
        state.budgetEdited = false;
        state.activeChip = null;
        state.ft = 1;
        state.planMoves = Array.from({ length: GW_LIST.length }, () => []);
        state.pendingOut = Array.from({ length: GW_LIST.length }, () => []);
        state.focusedOpenOutId = null;
        state.plans = {};
        state.activePlanKey = 'custom';
        state.selectedStep = 0;
        state.lastOptimizeFromStep = 0;
        state.rules.clear();
        state.rulesDirty = false;
        document.getElementById('bankInput').value = (state.bankTenths / 10).toFixed(1);
        document.getElementById('budgetInput').value = '100.0';
        document.getElementById('drawerBudgetInput').value = '100.0';
        setStatus(`Loaded optimal GW${GW_LIST[startIdx]} £100m template.`, 'ok');
        rebuildLedgerPlans(false);
      } finally {
        btn.disabled = false;
        btn.textContent = 'or try £100m template';
      }
    }, 15);
  });

  document.getElementById('btnOptions').addEventListener('click', () => { state.drawerOpen = !state.drawerOpen; updateControls(); });
  document.getElementById('rollBiasSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-rb]');
    if (!b) return;
    state.rollBias = Number(b.dataset.rb);
    syncSeg('rollBiasSeg', 'rb', b.dataset.rb);
    if (state.plans.best && (state.mode === 'transfers' || (state.baseSquad && state.horizon > 1))) runOptimize(state.lastOptimizeFromStep);
  });
  document.getElementById('chipWeekSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-cstep]');
    if (!b) return;
    const cs = Number(b.dataset.cstep);
    if (state.mode === 'wildcard') state.wcStep = cs;
    else if (state.mode === 'freehit') state.fhStep = cs;
    updateControls();
    if (state.plans.best && state.activeChip && state.activeChip.type === state.mode) runOptimize(state.lastOptimizeFromStep);
  });
  const syncBudgetInputs = (val) => {
    const n = Math.max(80, Math.min(130, Number(val || 100)));
    state.budgetTenths = Math.round(n * 10);
    state.budgetEdited = true;
    document.getElementById('budgetInput').value = n.toFixed(1);
    document.getElementById('drawerBudgetInput').value = n.toFixed(1);
    updateControls();
  };
  document.getElementById('budgetInput').addEventListener('change', e => syncBudgetInputs(e.target.value));
  document.getElementById('drawerBudgetInput').addEventListener('change', e => syncBudgetInputs(e.target.value));
  document.getElementById('ftMinus').addEventListener('click', () => { if (state.ft > 0) { state.ft--; updateControls(); if (state.baseSquad) rebuildLedgerPlans(true); } });
  document.getElementById('ftPlus').addEventListener('click', () => { if (state.ft < 5) { state.ft++; updateControls(); if (state.baseSquad) rebuildLedgerPlans(true); } });

  document.getElementById('btnResetConstraints').addEventListener('click', () => {
    state.rules.clear();
    state.rulesDirty = false;
    updateControls();
    if (state.plans[state.activePlanKey]) renderWorkspace();
  });

  document.getElementById('constraintsBar').addEventListener('change', e => {
    const sel = e.target.closest('select.rule-scope[data-rule-fid]');
    if (!sel) return;
    const fid = Number(sel.dataset.ruleFid);
    const rule = state.rules.get(fid);
    if (!rule) return;
    rule.scope = sel.value;
    state.rulesDirty = true;
    updateControls();
    if (state.plans[state.activePlanKey]) renderWorkspace();
  });

  document.getElementById('constraintsBar').addEventListener('click', e => {
    const del = e.target.closest('button[data-rule-del]');
    if (del) {
      const fid = Number(del.dataset.ruleDel);
      state.rules.delete(fid);
      state.rulesDirty = state.rules.size > 0;
      updateControls();
      if (state.plans[state.activePlanKey]) renderWorkspace();
      return;
    }
    const act = e.target.closest('button[data-rules-act]');
    if (!act) return;
    if (act.dataset.rulesAct === 'apply') {
      runOptimize(defaultConstraintsFromStep(activeGwIndices()));
    } else if (act.dataset.rulesAct === 'clear') {
      state.rules.clear();
      state.rulesDirty = false;
      updateControls();
      if (state.plans[state.activePlanKey]) renderWorkspace();
      setStatus('Cleared all locks and bans.', 'ok');
    }
  });

  document.getElementById('modeSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-mode]');
    if (!b) return;
    const prevMode = state.mode;
    state.mode = b.dataset.mode;
    syncSeg('modeSeg', 'mode', state.mode);
    const h = activeGwIndices().length;
    if (state.baseSquad && prevMode !== state.mode) {
      if (state.mode === 'wildcard') state.wcStep = Math.min(state.selectedStep, h - 1);
      else if (state.mode === 'freehit') state.fhStep = Math.min(state.selectedStep, h - 1);
    }
    if (state.mode === 'transfers' && state.activeChip) {
      state.activeChip = null;
      if (state.baseSquad) rebuildLedgerPlans(true);
    }
    updateControls();
  });

  document.getElementById('startGwSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-sidx]');
    if (!b) return;
    const nextIdx = Number(b.dataset.sidx);
    if (nextIdx === state.startGwIdx) return;
    state.startGwIdx = nextIdx;
    state.horizon = Math.max(1, GW_LIST.length - state.startGwIdx);
    state.wcStep = 0;
    state.fhStep = 0;
    state.selectedStep = 0;
    state.lastOptimizeFromStep = 0;
    state.activeChip = null;
    state.planMoves = Array.from({ length: GW_LIST.length }, () => []);
    state.pendingOut = Array.from({ length: GW_LIST.length }, () => []);
    state.focusedOpenOutId = null;
    updateControls();
    const gwi = activeGwIndices();
    const span = gwi.length === 1 ? `GW${GW_LIST[gwi[0]]}` : `GW${GW_LIST[gwi[0]]}–GW${GW_LIST[gwi[gwi.length - 1]]}`;
    if (state.plans.best) {
      runOptimize(0);
    } else if (state.baseSquad) {
      rebuildLedgerPlans(false);
      setStatus(`Planning from <b>${span}</b> — adjust <b>Free Transfers</b> if needed, then click Optimize.`, 'ok');
    }
  });

  document.getElementById('horizonSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-h]');
    if (!b || b.disabled) return;
    const maxH = Math.max(1, GW_LIST.length - state.startGwIdx);
    state.horizon = Math.min(Number(b.dataset.h), maxH);
    syncSeg('horizonSeg', 'h', state.horizon);
    updateControls();
    if (state.plans.best) runOptimize(Math.min(state.lastOptimizeFromStep, state.horizon - 1));
    else if (state.baseSquad) rebuildLedgerPlans(true);
  });

  document.getElementById('hitsSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-hits]');
    if (!b) return;
    state.maxHits = Number(b.dataset.hits);
    syncSeg('hitsSeg', 'hits', state.maxHits);
    updateControls();
  });

  document.getElementById('benchSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-bench]');
    if (!b) return;
    state.useBench = b.dataset.bench !== 'xi';
    syncSeg('benchSeg', 'bench', b.dataset.bench);
    updateControls();
    if (state.plans.best) runOptimize(state.lastOptimizeFromStep);
    else if (state.baseSquad) rebuildLedgerPlans(true);
  });

  document.getElementById('bankInput').addEventListener('change', () => {
    state.bankTenths = Math.max(0, Math.round(Number(document.getElementById('bankInput').value || 0) * 10));
    if (state.baseSquad) rebuildLedgerPlans(true);
    else updateControls();
  });

  document.getElementById('btnOptimize').addEventListener('click', () => runOptimize(null));
  document.getElementById('btnCancelAll').addEventListener('click', cancelAllTransfers);

  document.getElementById('planChips').addEventListener('click', e => {
    const c = e.target.closest('button[data-plan]');
    if (!c) return;
    state.activePlanKey = c.dataset.plan;
    renderWorkspace();
  });

  document.getElementById('planTimeline').addEventListener('click', e => {
    const cancelBtn = e.target.closest('button[data-cancel-step]');
    if (cancelBtn) {
      e.stopPropagation();
      cancelTransfer(Number(cancelBtn.dataset.cancelStep), Number(cancelBtn.dataset.cancelIdx));
      return;
    }
    const undoOpen = e.target.closest('button[data-undo-open-step]');
    if (undoOpen) {
      e.stopPropagation();
      undoPendingRemove(Number(undoOpen.dataset.undoOpenStep), Number(undoOpen.dataset.undoOpenId));
      return;
    }
    const card = e.target.closest('.gw-card[data-step]');
    if (!card) return;
    state.selectedStep = Number(card.dataset.step);
    state.focusedOpenOutId = null;
    renderWorkspace();
  });

  document.getElementById('inspectorTabs').addEventListener('click', e => {
    const b = e.target.closest('button[data-itab]');
    if (!b) return;
    state.inspectorTab = b.dataset.itab;
    const plan = state.plans[state.activePlanKey];
    const hold = state.plans.hold || plan;
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  });

  document.getElementById('topPosSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-pos]');
    if (!b) return;
    state.topPos = b.dataset.pos;
    state.topShowAll = false;
    syncSeg('topPosSeg', 'pos', state.topPos);
    const plan = state.plans[state.activePlanKey];
    const hold = state.plans.hold || plan;
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  });

  document.getElementById('btnAffordable').addEventListener('click', () => {
    state.topOnlyAffordable = !state.topOnlyAffordable;
    state.topShowAll = false;
    const plan = state.plans[state.activePlanKey];
    const hold = state.plans.hold || plan;
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  });

  document.getElementById('topSortSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-sort]');
    if (!b) return;
    setTopSort(b.dataset.sort);
  });

  document.getElementById('topSearch').addEventListener('input', e => {
    state.topQuery = e.target.value;
    const plan = state.plans[state.activePlanKey];
    const hold = state.plans.hold || plan;
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  });

  document.getElementById('btnShowAllPlayers').addEventListener('click', () => {
    state.topShowAll = true;
    const plan = state.plans[state.activePlanKey];
    const hold = state.plans.hold || plan;
    if (plan) renderPitchAndInspector(plan, plan.weeks[state.selectedStep], hold.weeks[state.selectedStep]);
  });

  ws.addEventListener('click', e => {
    const thSort = e.target.closest('button[data-th-sort]');
    if (thSort) {
      setTopSort(thSort.dataset.thSort);
      return;
    }
    const cancelBtn = e.target.closest('button[data-cancel-step]');
    if (cancelBtn) {
      e.stopPropagation();
      cancelTransfer(Number(cancelBtn.dataset.cancelStep), Number(cancelBtn.dataset.cancelIdx));
      return;
    }
    const undoOpen = e.target.closest('button[data-undo-open-step]');
    if (undoOpen) {
      e.stopPropagation();
      undoPendingRemove(Number(undoOpen.dataset.undoOpenStep), Number(undoOpen.dataset.undoOpenId));
      return;
    }
    const act = e.target.closest('button[data-act]');
    if (act) {
      e.stopPropagation();
      const a = act.dataset.act;
      const fid = Number(act.dataset.fid);
      if (a === 'lock') {
        toggleRule(fid, 'lock');
      } else if (a === 'ban' || a === 'sell') {
        toggleRule(fid, 'ban');
      } else if (a === 'remove-out') {
        removePlayerFromStep(state.selectedStep, fid);
      } else if (a === 'fill-open') {
        fillOpenSlot(state.selectedStep, Number(act.dataset.openOut), fid);
      } else if (a === 'bring-in') {
        openBringInModal(fid);
      } else if (a === 'focus-open') {
        const outP = pool.get(fid);
        state.focusedOpenOutId = fid;
        state.inspectorTab = 'top';
        if (outP) { state.topPos = outP.position; syncSeg('topPosSeg', 'pos', state.topPos); }
        renderWorkspace();
      }
      return;
    }
    // Clicking an empty '+ Add <POS>' slot card on the pitch or bench focuses it & opens All Players filtered to that position!
    const openCard = e.target.closest('[data-open-slot="1"]');
    if (openCard) {
      const outId = Number(openCard.dataset.openOut);
      const pos = openCard.dataset.pos;
      state.focusedOpenOutId = outId;
      state.inspectorTab = 'top';
      state.topPos = pos;
      state.topShowAll = false;
      syncSeg('topPosSeg', 'pos', pos);
      renderWorkspace();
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

  document.getElementById('swapList').addEventListener('click', e => {
    const btn = e.target.closest('button.swap-item[data-in]');
    if (!btn || btn.disabled) return;
    const outId = Number(btn.dataset.out);
    const inId = Number(btn.dataset.in);
    document.getElementById('swapModal').close();
    scheduleTransfer(state.selectedStep, outId, inId);
  });
  document.getElementById('swapClose').addEventListener('click', () => document.getElementById('swapModal').close());
  document.getElementById('swapModal').addEventListener('click', e => { if (e.target === e.currentTarget) e.currentTarget.close(); });

  try {
    const savedId = localStorage.getItem('fpl_team_id');
    if (savedId) document.getElementById('fplTeamId').value = savedId;
  } catch {}
  updateControls();
  if (location.hash === '#my-team') setTab('my-team');
})();
'''
