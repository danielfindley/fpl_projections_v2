"""Standalone HTML report for the isolated five-gameweek forecast."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .five_week import ROLE_COLORS, ROLE_NAMES, WeekForecast
from .five_week_optimizer_ui import (
    DEFAULT_FPL_WORKER_URL,
    OPTIMIZER_CSS,
    OPTIMIZER_HTML,
    OPTIMIZER_SOLVER_JS,
    OPTIMIZER_UI_JS,
)
from .viz import _KITS


def _histogram(samples: np.ndarray, scale: float = 1.0) -> List[Dict]:
    rounded = np.rint(np.asarray(samples, dtype=float)).astype(int)
    values, counts = np.unique(rounded, return_counts=True)
    return [
        {"value": round(float(value) / scale, 2), "probability": round(float(count / counts.sum()), 5)}
        for value, count in zip(values, counts)
    ]


def _distribution(samples: np.ndarray, scale: float = 1.0,
                  upside_threshold: float = 10.0) -> Dict:
    samples = np.asarray(samples, dtype=float) / scale
    return {
        "mean": round(float(samples.mean()), 3),
        "p10": round(float(np.percentile(samples, 10)), 2),
        "p25": round(float(np.percentile(samples, 25)), 2),
        "median": round(float(np.percentile(samples, 50)), 2),
        "p75": round(float(np.percentile(samples, 75)), 2),
        "p90": round(float(np.percentile(samples, 90)), 2),
        "upside": round(float(np.mean(samples >= upside_threshold)), 4),
        "upside_label": f"P({upside_threshold:g}+)",
        "histogram": _histogram(samples * scale, scale=scale),
    }


def attach_fpl_catalog(
    payload: Dict,
    bootstrap: Optional[Dict] = None,
    fetch_live: bool = True,
    worker_url: str = DEFAULT_FPL_WORKER_URL,
) -> Dict:
    """Attach FPL ``fpl_id``, ``price``, ``web_name``, ``team_short`` and extras.

    Every forecast player is matched onto FPL's ``bootstrap-static`` element
    table via ``FPLPipeline._match_fpl_actuals``, and the remaining unprojected
    FPL elements are appended under ``fpl_extras`` so any manager's 15-man
    squad resolves 15/15 cleanly inside the client-side optimizer.
    """
    payload.setdefault("meta", {})
    payload["meta"]["worker_url"] = worker_url
    payload["meta"]["kits"] = {k: list(v) for k, v in _KITS.items()}

    if bootstrap is None and fetch_live:
        try:
            import requests
            resp = requests.get(
                "https://fantasy.premierleague.com/api/bootstrap-static/",
                timeout=20,
            )
            resp.raise_for_status()
            bootstrap = resp.json()
        except Exception:
            bootstrap = None

    if not bootstrap or "elements" not in bootstrap:
        payload.setdefault("fpl_extras", [])
        return payload

    from .pipeline import FPLPipeline

    teams = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    shorts = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}
    pos_map = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    fpl_rows = [
        {
            "fpl_id": int(e["id"]),
            "player_name": f"{e.get('first_name', '')} {e.get('second_name', '')}".strip(),
            "web_name": str(e.get("web_name") or ""),
            "team": str(teams.get(e.get("team"), "")),
            "team_short": str(shorts.get(e.get("team"), "")),
            "position": pos_map.get(int(e.get("element_type", 3)), "MID"),
            "price": round(float(e.get("now_cost", 45)) / 10.0, 1),
            "status": str(e.get("status") or "a"),
            "chance": (
                int(e["chance_of_playing_next_round"])
                if e.get("chance_of_playing_next_round") is not None
                else None
            ),
            "news": str(e.get("news") or ""),
        }
        for e in bootstrap["elements"]
    ]
    fpl_df = pd.DataFrame(fpl_rows)
    players = payload.get("players", [])
    matched_fpl_ids = set()

    if players and len(fpl_df):
        matcher = FPLPipeline("data")
        p_names = pd.Series([p.get("name", "") for p in players])
        p_teams = pd.Series([p.get("team", "") for p in players])
        hits = matcher._match_fpl_actuals(p_names, fpl_df, p_teams)
        for player, row_idx in zip(players, hits):
            if row_idx is None:
                continue
            r = fpl_df.iloc[int(row_idx)]
            fid = int(r["fpl_id"])
            matched_fpl_ids.add(fid)
            player["fpl_id"] = fid
            player["web_name"] = str(r["web_name"])
            player["position"] = str(r["position"])
            player["price"] = float(r["price"])
            player["team_short"] = str(r["team_short"])
            player["status"] = str(r["status"])
            player["chance"] = None if pd.isna(r["chance"]) else int(r["chance"])
            player["news"] = str(r["news"])

    payload["fpl_extras"] = [
        {
            "fpl_id": r["fpl_id"],
            "name": r["player_name"],
            "web_name": r["web_name"],
            "team": r["team"],
            "team_short": r["team_short"],
            "position": r["position"],
            "price": r["price"],
            "status": r["status"],
            "chance": r["chance"],
            "news": r["news"],
        }
        for r in fpl_rows
        if r["fpl_id"] not in matched_fpl_ids
    ]
    return payload


def build_report_payload(
    forecasts: Dict[int, WeekForecast],
    season: str,
    model_metrics: Dict,
    bootstrap: Optional[Dict] = None,
    attach_fpl: bool = True,
) -> Dict:
    """Combine fixture rows and simulations into one player-level report payload."""
    gameweeks = sorted(forecasts)
    n_sims = next(
        (
            len(samples)
            for forecast in forecasts.values()
            for samples in forecast.simulations.values()
        ),
        0,
    )
    players: Dict[str, Dict] = {}
    total_samples: Dict[str, np.ndarray] = {}

    for gameweek in gameweeks:
        forecast = forecasts[gameweek]
        frame = forecast.predictions.reset_index(drop=True)
        if frame.empty:
            continue
        for player_id, indices in frame.groupby("player_id", sort=False).groups.items():
            idxs = list(indices)
            rows = frame.loc[idxs]
            first = rows.iloc[0]
            key = str(player_id)
            player = players.setdefault(key, {
                "id": key,
                "name": str(first.get("player_name", "")),
                "team": str(first.get("team", "")),
                "position": str(first.get("fpl_position", "MID")),
                "weeks": {},
            })
            # A DGW has multiple fixture rows. Summing samples with the same index
            # produces the gameweek total while keeping a single table column.
            sims = np.zeros(n_sims, dtype=float)
            for idx in idxs:
                sims += forecast.simulations[int(idx)]

            fixture_parts = []
            fixture_ids = []
            for _, row in rows.iterrows():
                opponent = str(row.get("opponent", ""))
                home = int(row.get("is_home", 0)) == 1
                fixture_parts.append(f"vs {opponent}" if home else f"@ {opponent}")
                teams = sorted([str(row.get("team", "")), opponent])
                fixture_ids.append(f"gw{gameweek}:{'|'.join(teams)}")

            role_prob = [float(rows[f"role_prob_{i}"].mean()) for i in range(4)]
            week_data = {
                "gameweek": int(gameweek),
                "fixture": " / ".join(fixture_parts),
                "fixture_ids": fixture_ids,
                "xpts": round(float(sims.mean()), 3),
                "appearance": round(float(1.0 - np.prod(1.0 - rows["pred_appear_prob"])), 4),
                "minutes": round(float(rows["pred_minutes_uncond"].sum()), 1),
                "minutes_if_playing": round(float(rows["pred_minutes"].mean()), 1),
                "xg": round(float(rows["pred_exp_goals"].sum()), 3),
                "xa": round(float(rows["pred_exp_assists"].sum()), 3),
                "clean_sheet": round(float(rows["pred_cs_prob"].mean()), 4),
                "roles": [round(value, 4) for value in role_prob],
                "distribution": _distribution(sims, upside_threshold=10),
            }
            player["weeks"][str(gameweek)] = week_data
            total_samples.setdefault(key, np.zeros(n_sims, dtype=float))
            total_samples[key] += sims

    for key, player in players.items():
        sims = total_samples[key]
        player["total"] = _distribution(sims, upside_threshold=30)
        player["average"] = _distribution(sims, scale=max(len(gameweeks), 1), upside_threshold=6)
        player["five_week_total"] = player["total"]["mean"]
        player["average_xpts"] = player["average"]["mean"]

    fixture_options = {}
    for player in players.values():
        for week in player["weeks"].values():
            for fixture_id in week["fixture_ids"]:
                _, teams = fixture_id.split(":", 1)
                fixture_options[fixture_id] = f"GW{week['gameweek']} · {teams.replace('|', ' v ')}"

    payload = {
        "meta": {
            "season": season,
            "gameweeks": gameweeks,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "n_simulations": n_sims,
            "model_metrics": model_metrics,
            "role_names": list(ROLE_NAMES),
            "role_colors": list(ROLE_COLORS),
        },
        "fixtures": [
            {"id": key, "label": fixture_options[key]}
            for key in sorted(fixture_options, key=lambda item: (int(item.split(":")[0][2:]), item))
        ],
        "players": sorted(players.values(), key=lambda player: player["average_xpts"], reverse=True),
    }
    if attach_fpl:
        attach_fpl_catalog(payload, bootstrap=bootstrap, fetch_live=(bootstrap is None))
    return payload


def render_five_week_html(payload: Dict, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if "kits" not in payload.get("meta", {}):
        payload.setdefault("meta", {})["kits"] = {k: list(v) for k, v in _KITS.items()}
    if "worker_url" not in payload.get("meta", {}):
        payload.setdefault("meta", {})["worker_url"] = DEFAULT_FPL_WORKER_URL
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (
        _HTML.replace("__OPTIMIZER_CSS__", OPTIMIZER_CSS)
        .replace("__OPTIMIZER_HTML__", OPTIMIZER_HTML)
        .replace("__OPTIMIZER_SOLVER_JS__", OPTIMIZER_SOLVER_JS)
        .replace("__OPTIMIZER_UI_JS__", OPTIMIZER_UI_JS)
        .replace("__REPORT_DATA__", data_json)
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path


_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FPL 5-Gameweek Forecast &amp; Transfer Planner</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0b0e11;
  --surface:#12161c;
  --surface-2:#171c24;
  --well:#0c1015;
  --border:rgba(255,255,255,.075);
  --border-strong:rgba(255,255,255,.14);
  --ink:#f1f5f9;
  --ink-2:#94a3b8;
  --ink-3:#64748b;
  --mint:#22c55e;
  --mint-soft:rgba(34,197,94,.14);
  --mint-line:rgba(34,197,94,.38);
  --gold:#f59e0b;
  --gold-soft:rgba(245,158,11,.14);
  --rose:#f43f5e;
  --rose-soft:rgba(244,63,94,.14);
  --sky:#38bdf8;
  --sky-soft:rgba(56,189,248,.14);
  --radius-lg:16px;
  --radius-md:12px;
  --radius-sm:8px;
  --font-sans:"Plus Jakarta Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
  --font-mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
  --shadow-card:0 1px 0 rgba(255,255,255,.04) inset,0 12px 32px rgba(0,0,0,.28);
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
[hidden]{display:none!important}
body{
  background:var(--bg);
  background-image:
    radial-gradient(ellipse 75% 420px at 50% -80px,rgba(34,197,94,.085),transparent 70%),
    radial-gradient(ellipse 45% 280px at 85% 0%,rgba(245,158,11,.045),transparent 70%);
  background-repeat:no-repeat;
  color:var(--ink);
  font:400 14px/1.55 var(--font-sans);
  padding:36px 24px 72px;
  -webkit-font-smoothing:antialiased;
}
.shell{width:100%;max-width:1400px;margin:0 auto}

/* Editorial Hero */
.hero{display:flex;flex-direction:column;align-items:center;text-align:center;margin-bottom:32px}
.kicker{
  display:inline-flex;align-items:center;gap:8px;
  font:700 11px/1 var(--font-sans);letter-spacing:.14em;text-transform:uppercase;
  color:var(--mint);background:var(--mint-soft);border:1px solid var(--mint-line);
  padding:6px 13px;border-radius:999px;margin-bottom:14px;
}
.kicker::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--mint);box-shadow:0 0 8px var(--mint)}
.hero h1{
  font-size:clamp(26px,3.2vw,38px);font-weight:800;letter-spacing:-.035em;line-height:1.12;
  color:#f8fafc;margin-bottom:10px;
}
.hero p{font-size:14.5px;color:var(--ink-2);max-width:680px;line-height:1.6}
.hero p strong{color:var(--ink);font-weight:600}
.badge{
  display:inline-block;margin-top:12px;
  font:500 11.5px/1 var(--font-mono);color:var(--ink-3);
  background:var(--surface);border:1px solid var(--border);
  border-radius:999px;padding:6px 14px;
}

/* Summary KPIs (Forecast Tab) */
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:20px}
.stat{
  padding:16px 20px;background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius-md);box-shadow:var(--shadow-card);
}
.stat span{display:block;color:var(--ink-3);font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:.09em}
.stat strong{display:block;font:700 20px/1.25 var(--font-mono);color:var(--ink);margin-top:6px;font-variant-numeric:tabular-nums}

/* Forecast Filters & Table */
.toolbar{display:grid;grid-template-columns:minmax(220px,1.6fr) repeat(3,minmax(150px,.7fr));gap:12px;margin-bottom:14px}
.control{
  width:100%;height:42px;border-radius:var(--radius-sm);
  border:1px solid var(--border-strong);background:var(--surface);color:var(--ink);
  padding:0 14px;font:500 13px var(--font-sans);outline:0;transition:border-color .15s,box-shadow .15s;
}
.control:focus{border-color:var(--mint);box-shadow:0 0 0 3px rgba(34,197,94,.12)}
.table-wrap{
  overflow:auto;border:1px solid var(--border);border-radius:var(--radius-lg);
  background:var(--surface);max-height:74vh;box-shadow:var(--shadow-card);
}
table{width:100%;min-width:1180px;border-collapse:separate;border-spacing:0}
th{
  position:sticky;top:0;z-index:3;background:var(--surface-2);color:var(--ink-3);
  text-align:left;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;
  border-bottom:1px solid var(--border-strong);padding:0;
}
th button{all:unset;box-sizing:border-box;cursor:pointer;width:100%;padding:13px 14px;transition:color .12s}
th button:hover{color:var(--ink)}
th.sorted button{color:var(--mint)}
td{padding:12px 14px;border-bottom:1px solid var(--border);vertical-align:middle}
tbody tr:hover td{background:rgba(255,255,255,.025)}
th:first-child,td:first-child{position:sticky;left:0;z-index:2;background:var(--surface)}
th:first-child{z-index:4;background:var(--surface-2)}
tbody tr:hover td:first-child{background:#181e26}
.player{display:flex;align-items:center;gap:12px;min-width:196px}
.pos{
  display:grid;place-items:center;width:36px;height:24px;border-radius:6px;
  background:rgba(255,255,255,.06);color:var(--ink-2);font:700 10.5px/1 var(--font-mono);flex-shrink:0;
}
.pos.GK{background:rgba(192,132,252,.15);color:#d8b4fe}
.pos.DEF{background:rgba(52,211,153,.14);color:#6ee7b7}
.pos.MID{background:rgba(56,189,248,.14);color:#7dd3fc}
.pos.FWD{background:rgba(251,191,36,.15);color:#fcd34d}
.name{font-weight:700;color:var(--ink);font-size:13.5px;letter-spacing:-.01em}
.team{font-size:11.5px;color:var(--ink-2);margin-top:1px}
.gwcell{min-width:148px}
.score{
  border:0;background:none;color:var(--ink);
  font:700 16px/1 var(--font-mono);font-variant-numeric:tabular-nums;
  padding:0 0 2px;cursor:pointer;border-bottom:1px dashed rgba(255,255,255,.22);
  transition:color .12s,border-color .12s;
}
.score:hover{color:var(--mint);border-color:var(--mint)}
.fixture{font-size:11.5px;color:var(--ink-2);margin-top:6px;max-width:146px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.subline{font-size:10.5px;color:var(--ink-3);margin-top:2px;font-variant-numeric:tabular-nums}
.totals{background:rgba(245,158,11,.035)}
.total-score{color:var(--gold)}
.empty{color:var(--ink-3)}
.no-results{text-align:center;color:var(--ink-2);padding:48px!important}
.legend{display:flex;justify-content:space-between;gap:16px;color:var(--ink-3);font-size:12px;margin-top:14px;padding:0 4px}
.legend strong{color:var(--ink-2)}

/* Glass Modals */
dialog{
  width:min(720px,calc(100% - 28px));margin:auto;
  border:1px solid var(--border-strong);border-radius:var(--radius-lg);
  background:var(--surface);color:var(--ink);
  box-shadow:0 24px 64px rgba(0,0,0,.65);
}
dialog::backdrop{background:rgba(6,9,13,.78);backdrop-filter:blur(4px)}
.modal-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;padding:20px 24px;border-bottom:1px solid var(--border)}
.modal-head h2{font-size:18px;font-weight:700;letter-spacing:-.02em;color:var(--ink)}
.modal-head p{color:var(--ink-2);font-size:12.5px;margin-top:3px}
.close{
  border:1px solid var(--border-strong);border-radius:8px;background:var(--surface-2);
  color:var(--ink-2);width:34px;height:34px;font-size:18px;cursor:pointer;
  display:grid;place-items:center;transition:all .15s;flex-shrink:0;
}
.close:hover{border-color:var(--mint);color:var(--ink)}
.modal-body{padding:20px 24px 24px}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.metric{background:var(--well);border:1px solid var(--border);border-radius:var(--radius-sm);padding:10px 12px}
.metric span{display:block;color:var(--ink-3);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.06em}
.metric strong{display:block;font:700 16px/1.2 var(--font-mono);color:var(--ink);margin-top:4px}
.chart{height:240px;margin:18px 0 8px}
.chart svg{width:100%;height:100%;overflow:visible}
.axis{stroke:rgba(255,255,255,.14);stroke-width:1}
.bar{fill:var(--mint);opacity:.82;rx:2}
.bar:hover{fill:var(--gold);opacity:1}
.chart text{fill:var(--ink-3);font-size:10px;font-family:var(--font-mono)}
.roles{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:16px}
.role{border-radius:var(--radius-sm);padding:10px 12px;background:var(--well);border:1px solid var(--border)}
.role i{display:block;height:3px;border-radius:3px;margin-bottom:7px}
.role span{color:var(--ink-3);font-size:10.5px}
.role strong{display:block;font:700 15px/1.2 var(--font-mono);color:var(--ink);margin-top:2px}
.method{margin-top:18px;padding-top:14px;border-top:1px solid var(--border);color:var(--ink-3);font-size:11.5px;line-height:1.55}
@media(max-width:860px){
  body{padding:20px 14px 48px}
  .summary{grid-template-columns:repeat(2,1fr)}
  .toolbar{grid-template-columns:1fr 1fr}
  .toolbar input{grid-column:1/-1}
  .metrics,.roles{grid-template-columns:repeat(2,1fr)}
  .legend{display:block}
  .legend span{display:block;margin-top:4px}
}
__OPTIMIZER_CSS__
</style>
</head>
<body>
<main class="shell">
  <header class="hero">
    <div class="kicker">Premier League · 5-Gameweek Model</div>
    <h1>FPL Forecast &amp; Transfer Planner</h1>
    <p>Fixture-level Monte Carlo projections with playing-time uncertainty carried forward. Inspect any player&rsquo;s points distribution, or switch to <strong>My Team &amp; Planner</strong> to optimize transfers across 1&ndash;5 gameweeks.</p>
    <div class="badge" id="generatedBadge"></div>
    <nav class="page-tabs" aria-label="Views">
      <button type="button" class="page-tab active" data-tab="forecast">Forecast Table</button>
      <button type="button" class="page-tab" data-tab="my-team">My Team &amp; Planner <span class="pill">1&ndash;5 GW</span></button>
    </nav>
  </header>
  <section class="view-pane" id="paneForecast">
    <section class="summary" id="summary"></section>
    <section class="toolbar" aria-label="Table filters">
      <input class="control" id="search" type="search" placeholder="Search player or club…">
      <select class="control" id="teamFilter"><option value="">All clubs</option></select>
      <select class="control" id="positionFilter"><option value="">All positions</option><option>GK</option><option>DEF</option><option>MID</option><option>FWD</option></select>
      <select class="control" id="fixtureFilter"><option value="">All fixtures</option></select>
    </section>
    <div class="table-wrap">
      <table><thead><tr id="headRow"><th data-key="name"><button>Player</button></th></tr></thead><tbody id="body"></tbody></table>
    </div>
    <div class="legend"><span><strong id="visibleCount"></strong> players shown · Default sort: average xPts</span><span>Unconditional xPts: zero-minute outcomes are included in every distribution.</span></div>
  </section>
__OPTIMIZER_HTML__
</main>
<dialog id="distributionModal">
  <div class="modal-head"><div><h2 id="modalTitle"></h2><p id="modalSubtitle"></p></div><button class="close" id="modalClose" aria-label="Close">×</button></div>
  <div class="modal-body"><div class="metrics" id="modalMetrics"></div><div class="chart" id="chart"></div><div class="roles" id="roles"></div><div class="method">Each bar is the probability of that points outcome across the Monte Carlo simulations. The role model separately learns absent, substitute, 60–79 minute, and 80+ minute outcomes for GW+1 through GW+5.</div></div>
</dialog>
<script id="reportData" type="application/json">__REPORT_DATA__</script>
<script>
const report=JSON.parse(document.getElementById('reportData').textContent);const gws=report.meta.gameweeks;const byId=new Map(report.players.map(p=>[p.id,p]));let sortKey='avg',sortDir='desc';
const fmt=n=>Number(n).toFixed(2);const pct=n=>`${Math.round(Number(n)*100)}%`;const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.getElementById('generatedBadge').textContent=`${report.meta.season} · ${report.meta.n_simulations.toLocaleString()} sims / fixture`;
const selected=report.meta.model_metrics.selected||'direct horizon';const score=report.meta.model_metrics[selected]?.multiclass_log_loss;
document.getElementById('summary').innerHTML=[['Window',`GW${gws[0]}–GW${gws.at(-1)}`],['Players',report.players.length],['Minutes Model',selected==='durability'?'Durability':'Baseline'],['Holdout Log Loss',score==null?'—':Number(score).toFixed(3)]].map(([a,b])=>`<div class="stat"><span>${a}</span><strong>${b}</strong></div>`).join('');
const head=document.getElementById('headRow');for(const gw of gws)head.insertAdjacentHTML('beforeend',`<th data-key="gw:${gw}"><button>GW${gw}</button></th>`);head.insertAdjacentHTML('beforeend','<th data-key="total"><button>5GW Total</button></th><th data-key="avg"><button>Avg / GW</button></th>');
const teams=[...new Set(report.players.map(p=>p.team))].sort();document.getElementById('teamFilter').insertAdjacentHTML('beforeend',teams.map(t=>`<option value="${esc(t)}">${esc(t)}</option>`).join(''));
document.getElementById('fixtureFilter').insertAdjacentHTML('beforeend',report.fixtures.map(f=>`<option value="${esc(f.id)}">${esc(f.label)}</option>`).join(''));
function valueFor(p,key){if(key==='name')return p.name.toLowerCase();if(key==='total')return p.five_week_total;if(key==='avg')return p.average_xpts;if(key.startsWith('gw:'))return p.weeks[key.slice(3)]?.xpts??-999;return 0}
function render(){const q=document.getElementById('search').value.trim().toLowerCase(),team=document.getElementById('teamFilter').value,pos=document.getElementById('positionFilter').value,fixture=document.getElementById('fixtureFilter').value;let rows=report.players.filter(p=>(!q||`${p.name} ${p.team}`.toLowerCase().includes(q))&&(!team||p.team===team)&&(!pos||p.position===pos)&&(!fixture||Object.values(p.weeks).some(w=>w.fixture_ids.includes(fixture))));rows.sort((a,b)=>{const av=valueFor(a,sortKey),bv=valueFor(b,sortKey),d=typeof av==='string'?av.localeCompare(bv):av-bv;return sortDir==='asc'?d:-d});document.querySelectorAll('th').forEach(th=>th.classList.toggle('sorted',th.dataset.key===sortKey));const body=document.getElementById('body');if(!rows.length){body.innerHTML=`<tr><td class="no-results" colspan="${gws.length+3}">No players match these filters.</td></tr>`}else body.innerHTML=rows.map(p=>{const weeks=gws.map(gw=>{const w=p.weeks[String(gw)];return w?`<td class="gwcell"><button class="score" data-player="${esc(p.id)}" data-scope="gw:${gw}">${fmt(w.xpts)}</button><div class="fixture" title="${esc(w.fixture)}">${esc(w.fixture)}</div><div class="subline">${pct(w.appearance)} play · ${Math.round(w.minutes)} xMin</div></td>`:'<td class="empty">—</td>'}).join('');const priceMeta=p.price!=null?` · £${Number(p.price).toFixed(1)}m`:'';return `<tr><td><div class="player"><span class="pos ${esc(p.position)}">${esc(p.position)}</span><div><div class="name">${esc(p.name)}</div><div class="team">${esc(p.team)}${priceMeta}</div></div></div></td>${weeks}<td class="totals"><button class="score total-score" data-player="${esc(p.id)}" data-scope="total">${fmt(p.five_week_total)}</button><div class="subline">P30+ ${pct(p.total.upside)}</div></td><td class="totals"><button class="score total-score" data-player="${esc(p.id)}" data-scope="average">${fmt(p.average_xpts)}</button><div class="subline">per GW</div></td></tr>`}).join('');document.getElementById('visibleCount').textContent=rows.length}
document.querySelectorAll('th button').forEach(btn=>btn.addEventListener('click',()=>{const key=btn.parentElement.dataset.key;if(sortKey===key)sortDir=sortDir==='desc'?'asc':'desc';else{sortKey=key;sortDir=key==='name'?'asc':'desc'}render()}));document.querySelectorAll('.control').forEach(el=>el.addEventListener(el.tagName==='INPUT'?'input':'change',render));
function metric(label,value){return `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`}
function makeChart(d){const h=d.histogram;if(!h.length)return '';const W=650,H=235,pad={l:34,r:8,t:10,b:28},max=Math.max(...h.map(x=>x.probability),.01),bw=(W-pad.l-pad.r)/h.length;let bars=h.map((x,i)=>{const bh=(H-pad.t-pad.b)*x.probability/max,xx=pad.l+i*bw,yy=H-pad.b-bh;return `<rect class="bar" x="${xx+1}" y="${yy}" width="${Math.max(bw-2,1)}" height="${bh}"><title>${x.value} pts: ${pct(x.probability)}</title></rect>`}).join('');const step=Math.max(1,Math.ceil(h.length/9));let labels=h.map((x,i)=>i%step===0?`<text x="${pad.l+(i+.5)*bw}" y="${H-8}" text-anchor="middle">${x.value}</text>`:'').join('');return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Points probability distribution"><line class="axis" x1="${pad.l}" y1="${H-pad.b}" x2="${W-pad.r}" y2="${H-pad.b}"/>${bars}${labels}<text x="4" y="18">${pct(max)}</text></svg>`}
function openDistribution(playerId,scope){const p=byId.get(playerId);let d,subtitle,roles=null;if(scope.startsWith('gw:')){const gw=scope.slice(3),w=p.weeks[gw];d=w.distribution;subtitle=`GW${gw} · ${w.fixture} · ${pct(w.appearance)} chance to play`;roles=w.roles}else if(scope==='total'){d=p.total;subtitle=`GW${gws[0]}–GW${gws.at(-1)} total`}else{d=p.average;subtitle=`Average per gameweek · GW${gws[0]}–GW${gws.at(-1)}`};document.getElementById('modalTitle').textContent=p.name;document.getElementById('modalSubtitle').textContent=subtitle;document.getElementById('modalMetrics').innerHTML=metric('Mean',fmt(d.mean))+metric('Median',fmt(d.median))+metric('P10',fmt(d.p10))+metric('P90',fmt(d.p90))+metric(d.upside_label,pct(d.upside));document.getElementById('chart').innerHTML=makeChart(d);document.getElementById('roles').innerHTML=roles?roles.map((v,i)=>`<div class="role"><i style="background:${report.meta.role_colors[i]}"></i><span>${report.meta.role_names[i]}</span><strong>${pct(v)}</strong></div>`).join(''):'';document.getElementById('distributionModal').showModal()}
document.getElementById('body').addEventListener('click',e=>{const btn=e.target.closest('.score');if(btn)openDistribution(btn.dataset.player,btn.dataset.scope)});document.getElementById('modalClose').addEventListener('click',()=>document.getElementById('distributionModal').close());document.getElementById('distributionModal').addEventListener('click',e=>{if(e.target===e.currentTarget)e.currentTarget.close()});render();
__OPTIMIZER_SOLVER_JS__
__OPTIMIZER_UI_JS__
</script>
</body></html>'''
