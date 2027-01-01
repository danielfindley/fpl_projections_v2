"""Unit tests for the five-week FPL team lookup & 1-5 GW transfer optimizer."""
import json
import re
import subprocess
from pathlib import Path

from src.five_week_viz import attach_fpl_catalog, render_five_week_html


def _synthetic_bootstrap_and_payload():
    """Build a compact deterministic 20-club, 36-player synthetic catalog + 5-GW payload."""
    teams = [
        (i + 1, f"Club {i + 1}", f"C{i + 1:02d}")
        for i in range(12)
    ]
    # 6 GK, 12 DEF, 12 MID, 6 FWD = 36 players across 12 clubs (3 per club max, plenty of combos)
    pos_specs = [
        (1, "GK", 6),
        (2, "DEF", 12),
        (3, "MID", 12),
        (4, "FWD", 6),
    ]
    elements = []
    players = []
    fpl_id = 1
    for etype, pos, count in pos_specs:
        for k in range(count):
            club_idx = (fpl_id - 1) % len(teams)
            tid, tname, tshort = teams[club_idx]
            price_t = 40 + (k % 6) * 10 + (15 if etype >= 3 else 0)  # £4.0m .. £10.5m
            first = f"P{fpl_id}"
            second = f"{pos}{k + 1}"
            full_name = f"{first} {second}"
            elements.append({
                "id": fpl_id,
                "first_name": first,
                "second_name": second,
                "web_name": second,
                "team": tid,
                "element_type": etype,
                "now_cost": price_t,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "news": "",
            })
            # Leave the last 2 players out of forecast to test fpl_extras fallback
            if fpl_id <= 34:
                # Deliberately set one player's position to '<NA>' to verify bootstrap repair
                raw_pos = "<NA>" if fpl_id == 10 else pos
                weeks = {}
                for gi, gw in enumerate([18, 19, 20, 21, 22]):
                    base = 2.0 + (k % 5) * 0.8 + (0.6 if etype >= 3 else 0.0)
                    swing = 1.8 if ((k + gi) % 4 == 0) else 0.0
                    val = round(base + swing, 2)
                    weeks[str(gw)] = {
                        "xpts": val,
                        "mean": val,
                        "median": val,
                        "p10": 1.0,
                        "p90": round(val * 2.1, 2),
                        "xmins": 85.0,
                        "p_start": 0.9,
                        "fixture": f"C{((club_idx + gi + 1) % len(teams)) + 1:02d} (H)",
                        "fixtures_count": 1,
                        "probs": [0.1, 0.2, 0.4, 0.2, 0.1],
                    }
                tot = round(sum(w["xpts"] for w in weeks.values()), 2)
                players.append({
                    "id": str(1000 + fpl_id),
                    "name": full_name,
                    "team": tname,
                    "position": raw_pos,
                    "total_xpts": tot,
                    "total_dist": {"mean": tot, "median": tot, "p10": 8.0, "p90": tot * 1.5, "probs": [0.2] * 5},
                    "weeks": weeks,
                })
            fpl_id += 1

    bootstrap = {
        "teams": [{"id": tid, "name": tname, "short_name": tshort} for tid, tname, tshort in teams],
        "elements": elements,
    }
    payload = {
        "meta": {
            "gameweeks": [18, 19, 20, 21, 22],
            "generated_at": "2026-12-27T19:00:00Z",
            "n_sims": 1000,
        },
        "players": players,
    }
    return bootstrap, payload


def test_attach_fpl_catalog_matches_repairs_pos_and_adds_extras():
    bootstrap, payload = _synthetic_bootstrap_and_payload()
    enriched = attach_fpl_catalog(payload, bootstrap=bootstrap, fetch_live=False)

    assert len(enriched["players"]) == 34
    assert all(p.get("fpl_id") is not None for p in enriched["players"])
    assert all(p.get("price") is not None for p in enriched["players"])
    # Player #10 had '<NA>' position and must be repaired to official FPL 'DEF'
    p10 = next(p for p in enriched["players"] if p["fpl_id"] == 10)
    assert p10["position"] == "DEF"
    assert all(p["position"] in {"GK", "DEF", "MID", "FWD"} for p in enriched["players"])

    # The 2 players omitted from forecast should appear in fpl_extras
    extras = enriched.get("fpl_extras", [])
    assert {e["fpl_id"] for e in extras} == {35, 36}
    assert "worker_url" in enriched["meta"]
    assert "kits" in enriched["meta"] and len(enriched["meta"]["kits"]) >= 10


def test_render_html_and_js_solver_invariants(tmp_path: Path):
    bootstrap, payload = _synthetic_bootstrap_and_payload()
    enriched = attach_fpl_catalog(payload, bootstrap=bootstrap, fetch_live=False)
    out_html = tmp_path / "five_week_test.html"
    render_five_week_html(enriched, out_html)

    text = out_html.read_text(encoding="utf-8")
    assert 'id="paneForecast"' in text
    assert 'id="paneMyTeam"' in text
    assert 'id="btnOptimize"' in text
    assert 'id="btnApplyPlan"' not in text
    assert 'id="btnCancelAll"' in text
    assert 'id="rollBiasSeg"' in text
    assert 'id="startGwSeg"' in text
    assert 'id="chipWeekSeg"' in text
    assert 'data-mode="freehit"' in text
    assert 'id="drawerBudgetInput"' in text
    assert 'id="constraintsBar"' in text
    assert 'id="inspectorTabs"' in text
    assert 'id="itabTop"' in text
    assert 'id="topSortPriceBtn"' in text
    assert 'id="btnAffordable"' in text
    assert 'id="slotBanner"' in text
    assert '.table-wrap table{width:100%;min-width:1120px' in text
    assert '.squad-tbl{width:100%;min-width:0' in text
    assert '.is-owned' in text
    assert '[hidden]{display:none!important}' in text
    assert not re.findall(r"__[A-Z0-9_]+__", text)

    node_script = r"""
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync(process.argv[1], 'utf8');
const dm = html.match(/<script id="reportData" type="application\/json">([\s\S]*?)<\/script>/);
if (!dm) throw new Error('Missing reportData');
const report = JSON.parse(dm[1]);

const sm = html.match(/<script>([\s\S]*?)<\/script>/);
if (!sm) throw new Error('Missing <script>');
const fullScript = sm[1];
new vm.Script(fullScript);

const s0 = fullScript.indexOf('const FORMATIONS =');
const s1 = fullScript.indexOf('// === My Team & 1-5 Week Optimizer UI Controller ===');
const solverCode = fullScript.slice(s0, s1) + '\nmodule.exports = { buildPlayerPool, evalWeek, evalWeekFast, optimizeWildcard, optimizeWithWildcard, optimizeWithFreeHit, optimizeTransferPlan, optimizeFromStep, evaluateHoldPlan, evaluateTransferLedger, squadCost };';
const mod = { exports: {} };
new vm.Script(solverCode).runInNewContext({ module: mod, exports: mod.exports, console, performance });
const S = mod.exports;

const { pool, gws } = S.buildPlayerPool(report);
const fast = pool._fast;
if (pool.size !== 36) throw new Error('Expected 36 players in pool, got ' + pool.size);

// 1. Verify evalWeekFast === evalWeek on 50 random squads across all 5 GWs & bench modes
const byPos = { GK: [], DEF: [], MID: [], FWD: [] };
for (const p of pool.values()) byPos[p.position].push(p);
let seed = 7;
const rng = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
for (let t = 0; t < 50; t++) {
  const sq = [];
  const used = new Set();
  for (const [pos, cnt] of [['GK', 2], ['DEF', 5], ['MID', 5], ['FWD', 3]]) {
    let added = 0;
    while (added < cnt) {
      const p = byPos[pos][Math.floor(rng() * byPos[pos].length)];
      if (!used.has(p.fpl_id)) { used.add(p.fpl_id); sq.push(p.fpl_id); added++; }
    }
  }
  const sqIdx = new Int16Array(15);
  for (let i = 0; i < 15; i++) sqIdx[i] = fast.fplToIdx.get(sq[i]);
  for (let g = 0; g < gws.length; g++) {
    for (const ub of [true, false]) {
      const d = Math.abs(S.evalWeek(sq, g, pool, ub).eff - S.evalWeekFast(sqIdx, g, fast, ub));
      if (d > 1e-9) throw new Error('evalWeekFast drift: ' + d);
    }
  }
}

function checkSquad(sq, maxBudgetT) {
  if (sq.length !== 15 || new Set(sq).size !== 15) throw new Error('Invalid squad uniqueness/length');
  const pc = { GK: 0, DEF: 0, MID: 0, FWD: 0 };
  const cc = new Map();
  let cost = 0;
  for (const id of sq) {
    const p = pool.get(id);
    pc[p.position]++;
    cc.set(p.team_short, (cc.get(p.team_short) || 0) + 1);
    cost += p.price_t;
  }
  if (pc.GK !== 2 || pc.DEF !== 5 || pc.MID !== 5 || pc.FWD !== 3) throw new Error('Bad quotas');
  for (const c of cc.values()) if (c > 3) throw new Error('Club cap > 3');
  if (maxBudgetT != null && cost > maxBudgetT) throw new Error('Over budget');
}

// 2. Wildcard test with locked player & budget cap
const wc = S.optimizeWildcard(pool, [0, 1, 2, 3, 4], 980, { locked: [1], useBench: true });
if (!wc) throw new Error('Wildcard failed');
checkSquad(wc.squad, 980);
if (!wc.squad.includes(1)) throw new Error('Wildcard ignored lock');

// 3. Transfer plan from a weak starting squad (incl. an fpl_extra with 0 xPts)
const initSq = [1, 2, 7, 8, 9, 10, 11, 19, 20, 21, 22, 23, 31, 35, 36];
checkSquad(initSq, null);
const hold = S.evaluateHoldPlan(pool, initSq, 50, 2, [0, 1, 2, 3, 4], true);
const plan = S.optimizeTransferPlan(pool, initSq, 50, 2, [0, 1, 2, 3, 4], {
  locked: [1],
  forceSell: [35],
  maxTotalHits: 1,
  maxPerGw: 2,
  useBench: true,
});
if (!plan) throw new Error('Transfer plan failed');
if (plan.totalEff <= hold.totalEff) throw new Error('Expected plan to beat hold');
if (plan.totalHits > 1) throw new Error('Exceeded maxTotalHits');
for (const wk of plan.weeks) {
  checkSquad(wk.squad, null);
  if (wk.bankAfter < 0) throw new Error('Negative bank');
  if (!wk.squad.includes(1)) throw new Error('Lock violated');
  if (wk.ftAfter > 5 || wk.ftAfter < 1) throw new Error('Bad FT rollover: ' + wk.ftAfter);
}
if (plan.weeks[0].squad.includes(35)) throw new Error('ForceSell violated in GW1');

// 4. Overall total-transfer cap across 5 GWs (e.g. maxTotalTransfers = 2)
const capped = S.optimizeTransferPlan(pool, initSq, 50, 2, [0, 1, 2, 3, 4], {
  maxTotalTransfers: 2,
  maxTotalHits: 0,
  useBench: true,
});
if (!capped) throw new Error('Capped transfer plan failed');
if (capped.totalTransfers > 2) throw new Error('Exceeded maxTotalTransfers: ' + capped.totalTransfers);
if (capped.totalEff <= hold.totalEff) throw new Error('Expected capped plan to beat hold');
for (const wk of capped.weeks) {
  checkSquad(wk.squad, null);
  if (wk.bankAfter < 0) throw new Error('Negative bank on capped plan');
}

// 5. Interactive transfer ledger: chain collapse, reverse cancel, multi-week carry-forward, downstream cleanup
const gwi5 = [0, 1, 2, 3, 4];
// Same-GW chain: 35 -> 32 then 32 -> 33 should collapse into 1 move (35 -> 33)
const chain = S.evaluateTransferLedger(pool, initSq, 100, 1, gwi5, [[{ outId: 35, inId: 32 }, { outId: 32, inId: 33 }], [], [], [], []], true);
if (chain.totalTransfers !== 1 || chain.weeks[0].moves[0].outId !== 35 || chain.weeks[0].moves[0].inId !== 33) {
  throw new Error('Same-GW chain collapse failed: ' + JSON.stringify(chain.weeks[0].moves));
}
if (!chain.weeks.every(w => w.squad.includes(33) && !w.squad.includes(35))) {
  throw new Error('Transfer did not carry forward across all 5 GWs');
}
// Reverse cancel in same GW: 35 -> 32 then 32 -> 35 should cancel to 0 moves
const rev = S.evaluateTransferLedger(pool, initSq, 100, 1, gwi5, [[{ outId: 35, inId: 32 }, { outId: 32, inId: 35 }], [], [], [], []], true);
if (rev.totalTransfers !== 0) throw new Error('Same-GW reverse cancel failed: ' + rev.totalTransfers);
// Downstream cleanup: GW2 tries to sell 32 without GW1 bringing 32 in -> dropped safely
const dep = S.evaluateTransferLedger(pool, initSq, 100, 1, gwi5, [[], [{ outId: 32, inId: 33 }], [], [], []], true);
if (dep.totalTransfers !== 0 || dep.droppedDownstream !== 1) {
  throw new Error('Downstream invalid move cleanup failed: ' + JSON.stringify({ t: dep.totalTransfers, d: dep.droppedDownstream }));
}

// 6. Remove-first open slots + multi-transfer budget pooling in any order + partial-squad evalWeek safety
// Start with £0.0m bank: remove pricey FWD #36 (£10.5m) + cheap MID #19 (£5.5m) -> £16.0m freed.
// First fill MID slot with pricey MID #24 (£10.5m) while FWD #36 is still pending open!
const midStep = S.evaluateTransferLedger(pool, initSq, 0, 2, gwi5, [[{ outId: 19, inId: 24 }], [], [], [], []], true, 4, [[36], [], [], [], []]);
if (midStep.totalTransfers !== 1 || midStep.totalOpen !== 1 || midStep.weeks[0].squad.length !== 14) {
  throw new Error('Pending open slot + budget pooling failed: ' + JSON.stringify({ t: midStep.totalTransfers, o: midStep.totalOpen, len: midStep.weeks[0].squad.length }));
}
if (midStep.weeks[0].bankAfter !== 55) throw new Error('Expected £5.5m (55 tenths) ITB after freeing #36 and upgrading #19->#24, got ' + midStep.weeks[0].bankAfter);
// Now fill the open FWD slot with cheap FWD #31? (#31 is in squad, use #32 which is £6.5m? wait bank is 55 so pick cheapest FWD or test batch!)
// Actually with bank=0, #36 is price_t=105, #19 is 55, #24 is 105 -> bankAfter=55; FWD #31 is already in squad, so check #32 (65) with bank=10:
const fullBatch = S.evaluateTransferLedger(pool, initSq, 10, 2, gwi5, [[{ outId: 19, inId: 24 }, { outId: 36, inId: 32 }], [], [], [], []], true);
if (fullBatch.totalTransfers !== 2 || fullBatch.weeks[0].bankAfter !== 0) {
  throw new Error('Batch paired transfer failed: ' + JSON.stringify({ t: fullBatch.totalTransfers, b: fullBatch.weeks[0].bankAfter }));
}
// Partial squad with 0 GKs and 2 DEFs must still evaluate cleanly without throwing
const partialEv = S.evalWeek([7, 8, 19, 20, 21, 22, 23, 31, 35, 36], 0, pool, true);
if (!partialEv || !Number.isFinite(partialEv.eff)) throw new Error('Partial evalWeek failed');

// 7. Roll Bias incentivizes banking FTs (High rollBias should leave >= FTs and use <= transfers vs Off)
const rbOff = S.optimizeTransferPlan(pool, initSq, 50, 2, gwi5, { rollBias: 0, maxTotalHits: 0, useBench: true });
const rbHigh = S.optimizeTransferPlan(pool, initSq, 50, 2, gwi5, { rollBias: 1.0, maxTotalHits: 0, useBench: true });
if (rbHigh.ftEnd < rbOff.ftEnd || rbHigh.totalTransfers > rbOff.totalTransfers) {
  throw new Error('Roll Bias failed to protect FTs: ' + JSON.stringify({ off: { t: rbOff.totalTransfers, f: rbOff.ftEnd }, high: { t: rbHigh.totalTransfers, f: rbHigh.ftEnd } }));
}

// 8. Per-GW Lock of an UNOWNED player in GW2 (step 1) + Ban of a top unowned player + Ban of an owned player from GW2+
// Player 34 is an unowned pricey FWD in synthetic pool; player 32 is another top unowned FWD; player 35 is an owned weak FWD.
const lockPlan = S.optimizeTransferPlan(pool, initSq, 10, 1, gwi5, {
  lockByStep: [[], [34], [], [], []],
  banByStep: [[32], [32, 35], [32, 35], [32, 35], [32, 35]],
  maxTotalHits: 2,
  maxPerGw: 3,
  useBench: true,
});
if (!lockPlan || lockPlan.unmetConstraints.length !== 0) {
  throw new Error('Per-GW lock/ban failed: ' + JSON.stringify(lockPlan && lockPlan.unmetConstraints));
}
if (!lockPlan.weeks[1].squad.includes(34)) throw new Error('Locked player 34 missing in GW2');
for (let s = 0; s < 5; s++) {
  checkSquad(lockPlan.weeks[s].squad, null);
  if (lockPlan.weeks[s].bankAfter < 0) throw new Error('Negative bank on lockPlan');
  if (lockPlan.weeks[s].squad.includes(32)) throw new Error('Banned player 32 present in step ' + s);
  if (s >= 1 && lockPlan.weeks[s].squad.includes(35)) throw new Error('Banned-from-GW2 player 35 present in step ' + s);
}

// 9. Wildcard with Lock & Ban
const wcRule = S.optimizeWildcard(pool, gwi5, 1000, { locked: [34], excluded: [32], useBench: true });
if (!wcRule) throw new Error('Wildcard with lock & ban failed');
checkSquad(wcRule.squad, 1000);
if (!wcRule.squad.includes(34) || wcRule.squad.includes(32)) {
  throw new Error('Wildcard violated lock/ban');
}

// 10. Real FPL selling prices (50% profit tax): selling credits sell_t, re-buying costs now price_t, Wildcard keeps owned at sell_t
// Player #36 has price_t=105 (£10.5m). Give #36 a real selling price of 95 (£9.5m, e.g. bought at £8.5m).
const sellMap = new Map([[36, 95]]);
// Starting bank=5 (£0.5m): selling #36 frees 95 -> total 100, so buying #32 (price_t=65) leaves bank=35 (NOT 45!)
const spLedger = S.evaluateTransferLedger(pool, initSq, 5, 2, gwi5, [[{ outId: 36, inId: 32 }], [], [], [], []], true, 4, null, sellMap);
if (spLedger.weeks[0].bankAfter !== 35) {
  throw new Error('Expected bankAfter=35 using sellPrice=95, got ' + spLedger.weeks[0].bankAfter);
}
// Selling #36 in GW1 (+95) then re-buying #36 in GW2 (-105) then selling #36 again in GW3 (+105!)
const spRebuy = S.evaluateTransferLedger(pool, initSq, 20, 2, gwi5, [
  [{ outId: 36, inId: 32 }],
  [{ outId: 32, inId: 36 }],
  [{ outId: 36, inId: 32 }],
  [], [],
], true, 4, null, sellMap);
// GW1: 20 + 95 - 65 = 50; GW2: 50 + 65 - 105 = 10; GW3: 10 + 105 - 65 = 50 (re-bought at 105 -> sells at 105!)
if (spRebuy.weeks[0].bankAfter !== 50 || spRebuy.weeks[1].bankAfter !== 10 || spRebuy.weeks[2].bankAfter !== 50) {
  throw new Error('Selling price re-buy reset failed: ' + spRebuy.weeks.slice(0, 3).map(w => w.bankAfter));
}
// Optimizer must respect real selling prices and match evaluateTransferLedger bank to the exact tenth!
const spOpt = S.optimizeTransferPlan(pool, initSq, 5, 2, gwi5, { sellPrices: sellMap, maxTotalHits: 1, useBench: true });
const spOptMoves = spOpt.weeks.map(w => w.moves.map(m => ({ outId: m.outId, inId: m.inId })));
const spOptChk = S.evaluateTransferLedger(pool, initSq, 5, 2, gwi5, spOptMoves, true, 4, null, sellMap);
if (spOpt.bankEnd !== spOptChk.bankEnd || Math.abs(spOpt.totalEff - spOptChk.totalEff) > 1e-6) {
  throw new Error('Optimizer sellPrices bank/eff mismatch: ' + JSON.stringify({ opt: spOpt.bankEnd, chk: spOptChk.bankEnd }));
}
// Wildcard with sellPrices: keeping owned #36 only costs 95 (not 105)
const wcSell = S.optimizeWildcard(pool, gwi5, 960, { locked: [36], sellPrices: sellMap, useBench: true });
if (!wcSell || !wcSell.squad.includes(36) || wcSell.cost > 960) {
  throw new Error('Wildcard with sellPrices failed');
}

// 11. Separate Wildcard mode (GW1 & GW2) with pre/post-WC transfers, FT preservation, & wcHold comparison
const wc0 = S.optimizeWithWildcard(pool, initSq, 50, 2, gwi5, { wcStep: 0, sellPrices: sellMap, maxTotalHits: 1, useBench: true });
if (!wc0 || !wc0.chip || wc0.chip.type !== 'wildcard' || wc0.chip.step !== 0) {
  throw new Error('optimizeWithWildcard(wcStep=0) failed');
}
if (wc0.weeks[0].chip !== 'wildcard' || wc0.weeks[0].ftAfter !== 2) {
  throw new Error('Wildcard must preserve banked FTs (expected 2, got ' + wc0.weeks[0].ftAfter + ')');
}
if (!wc0.wcHoldPlan || wc0.totalEff < wc0.wcHoldPlan.totalEff - 1e-6) {
  throw new Error('WC with post-WC transfers should be >= WC Hold Only');
}
for (const wk of wc0.weeks) {
  checkSquad(wk.squad, null);
  if (wk.bankAfter < 0) throw new Error('Negative bank in wc0');
}
const wc1 = S.optimizeWithWildcard(pool, initSq, 50, 2, gwi5, { wcStep: 1, sellPrices: sellMap, maxTotalHits: 1, useBench: true });
if (!wc1 || !wc1.chip || wc1.chip.type !== 'wildcard' || wc1.chip.step !== 1 || wc1.weeks[1].chip !== 'wildcard') {
  throw new Error('optimizeWithWildcard(wcStep=1) failed');
}
const wc1Moves = wc1.weeks.map(w => w.moves.map(m => ({ outId: m.outId, inId: m.inId })));
const wc1Chk = S.evaluateTransferLedger(pool, initSq, 50, 2, gwi5, wc1Moves, true, 4, null, sellMap, wc1.chip);
if (wc1.bankEnd !== wc1Chk.bankEnd || Math.abs(wc1.totalEff - wc1Chk.totalEff) > 1e-6) {
  throw new Error('WC GW2 ledger parity failed');
}

// 12. Separate Free Hit mode (GW1 & GW2): 1-GW optimal squad, reverts next GW, preserves FTs!
const fh0 = S.optimizeWithFreeHit(pool, initSq, 50, 2, gwi5, { fhStep: 0, sellPrices: sellMap, maxTotalHits: 1, useBench: true });
if (!fh0 || !fh0.chip || fh0.chip.type !== 'freehit' || fh0.chip.step !== 0 || fh0.weeks[0].chip !== 'freehit') {
  throw new Error('optimizeWithFreeHit(fhStep=0) failed');
}
if (fh0.weeks[0].ftAfter !== 2) throw new Error('FH GW1 must preserve 2 FT, got ' + fh0.weeks[0].ftAfter);
// GW2 after GW1 FH must be derived from initSq (NOT the GW1 FH squad)
const fh0Gw2DiffFromInit = fh0.weeks[1].squad.filter(id => !initSq.includes(id)).length;
if (fh0Gw2DiffFromInit !== fh0.weeks[1].moves.length) {
  throw new Error('FH GW1 did not revert to initSq in GW2: diff=' + fh0Gw2DiffFromInit + ' moves=' + fh0.weeks[1].moves.length);
}
const fh1 = S.optimizeWithFreeHit(pool, initSq, 50, 2, gwi5, { fhStep: 1, sellPrices: sellMap, maxTotalHits: 0, useBench: true });
if (!fh1 || !fh1.chip || fh1.chip.type !== 'freehit' || fh1.chip.step !== 1 || fh1.weeks[1].chip !== 'freehit') {
  throw new Error('optimizeWithFreeHit(fhStep=1) failed');
}
// GW2 FH preserves FT from end of GW1 without adding +1
if (fh1.weeks[1].ftAfter !== fh1.weeks[0].ftAfter) {
  throw new Error('FH GW2 changed FT count: ' + fh1.weeks[0].ftAfter + ' -> ' + fh1.weeks[1].ftAfter);
}
// GW3 after GW2 FH must revert to GW1 squad + GW3 moves ONLY!
const gw1Sq = fh1.weeks[0].squad;
const gw3DiffFromGw1 = fh1.weeks[2].squad.filter(id => !gw1Sq.includes(id)).length;
if (gw3DiffFromGw1 !== fh1.weeks[2].moves.length) {
  throw new Error('FH GW2 did not revert to GW1 squad in GW3: diff=' + gw3DiffFromGw1 + ' moves=' + fh1.weeks[2].moves.length);
}
const fh1Moves = fh1.weeks.map(w => w.moves.map(m => ({ outId: m.outId, inId: m.inId })));
const fh1Chk = S.evaluateTransferLedger(pool, initSq, 50, 2, gwi5, fh1Moves, true, 4, null, sellMap, fh1.chip);
if (fh1.bankEnd !== fh1Chk.bankEnd || Math.abs(fh1.totalEff - fh1Chk.totalEff) > 1e-6) {
  throw new Error('FH GW2 ledger parity failed');
}
// Guest Free Hit for GW3 (step 2) without a loaded squad
const fhGuest = S.optimizeWithFreeHit(pool, null, 0, 1, [2], { fhStep: 0, budgetTenths: 1000, useBench: true });
if (!fhGuest || fhGuest.weeks.length !== 1 || fhGuest.weeks[0].gwIdx !== 2 || fhGuest.chip.type !== 'freehit') {
  throw new Error('Guest Free Hit failed');
}
checkSquad(fhGuest.squad, 1000);

// 13. Non-zero Start GW (e.g. start from GW19 -> gwIndices = [1, 2, 3, 4]) across Transfers, Wildcard, and Free Hit!
const gwiFrom2 = [1, 2, 3, 4];
const holdFrom2 = S.evaluateHoldPlan(pool, initSq, 50, 3, gwiFrom2, true, sellMap);
if (holdFrom2.weeks.length !== 4 || holdFrom2.weeks[0].gwIdx !== 1 || holdFrom2.weeks[3].gwIdx !== 4) {
  throw new Error('Hold from GW2 bad gwIdx slice');
}
const trFrom2 = S.optimizeTransferPlan(pool, initSq, 50, 3, gwiFrom2, { sellPrices: sellMap, maxTotalHits: 1, useBench: true });
if (!trFrom2 || trFrom2.weeks.length !== 4 || trFrom2.weeks[0].gwIdx !== 1 || trFrom2.totalEff <= holdFrom2.totalEff) {
  throw new Error('Transfer plan starting at GW2 failed');
}
const wcFrom2 = S.optimizeWithWildcard(pool, initSq, 50, 3, gwiFrom2, { wcStep: 1, sellPrices: sellMap, maxTotalHits: 1, useBench: true });
if (!wcFrom2 || wcFrom2.weeks.length !== 4 || wcFrom2.chip.gwIdx !== 2 || wcFrom2.weeks[1].chip !== 'wildcard') {
  throw new Error('Wildcard starting at GW2 (chip in GW3) failed');
}
const fhFrom2 = S.optimizeWithFreeHit(pool, initSq, 50, 3, gwiFrom2, { fhStep: 0, sellPrices: sellMap, maxTotalHits: 1, useBench: true });
if (!fhFrom2 || fhFrom2.weeks.length !== 4 || fhFrom2.chip.gwIdx !== 1 || fhFrom2.weeks[0].chip !== 'freehit' || fhFrom2.weeks[0].ftAfter !== 3) {
  throw new Error('Free Hit starting at GW2 failed');
}
const fhFrom2Diff = fhFrom2.weeks[1].squad.filter(id => !initSq.includes(id)).length;
if (fhFrom2Diff !== fhFrom2.weeks[1].moves.length) {
  throw new Error('FH starting at GW2 did not revert in GW3');
}

// 14. Optimize from any GW while KEEPING prior manual transfers (exact squad, sellPrices, bank, FTs)!
// Make 2 manual transfers in GW1 (step 0): #36 -> #32 (using sellPrice=95!) and #35 -> #33, then optimize from GW2 (fromStep=1)
const gw1Manual = [{ outId: 36, inId: 32 }, { outId: 35, inId: 33 }];
const pre1 = S.evaluateTransferLedger(pool, initSq, 50, 2, [0], [gw1Manual], true, 4, null, sellMap);
const holdAfterGw1 = S.evaluateTransferLedger(pool, initSq, 50, 2, gwi5, [gw1Manual, [], [], [], []], true, 4, null, sellMap);
const optFromGw2 = S.optimizeFromStep(pool, initSq, 50, 2, gwi5, {
  mode: 'transfers',
  fromStep: 1,
  prefixMoves: [gw1Manual, [{ outId: 19, inId: 24 }], [], [], []], // old GW2 move must be replaced, GW1 kept!
  sellPrices: sellMap,
  maxTotalHits: 1,
  useBench: true,
});
if (!optFromGw2 || optFromGw2.error || !optFromGw2.plan) {
  throw new Error('optimizeFromStep(fromStep=1) failed: ' + JSON.stringify(optFromGw2));
}
const p2 = optFromGw2.plan;
if (p2.weeks.length !== 5 || p2.weeks[0].moves.length !== 2) throw new Error('GW1 moves were not preserved');
if (p2.weeks[0].moves[0].outId !== 36 || p2.weeks[0].moves[0].inId !== 32 || p2.weeks[0].moves[1].outId !== 35 || p2.weeks[0].moves[1].inId !== 33) {
  throw new Error('GW1 manual moves altered: ' + JSON.stringify(p2.weeks[0].moves));
}
if (p2.weeks[0].bankAfter !== pre1.bankEnd || p2.weeks[1].ftBefore !== pre1.ftEnd) {
  throw new Error('GW1->GW2 bank/FT handoff mismatch');
}
if (p2.totalEff <= holdAfterGw1.totalEff) {
  throw new Error('Expected optimizeFromStep(fromStep=1) to beat holding post-GW1 squad');
}
for (const wk of p2.weeks) {
  checkSquad(wk.squad, null);
  if (wk.bankAfter < 0) throw new Error('Negative bank in optFromGw2');
}
// Ledger parity across full 5 GWs
const p2Moves = p2.weeks.map(w => w.moves.map(m => ({ outId: m.outId, inId: m.inId })));
const p2Chk = S.evaluateTransferLedger(pool, initSq, 50, 2, gwi5, p2Moves, true, 4, null, sellMap);
if (p2.bankEnd !== p2Chk.bankEnd || Math.abs(p2.totalEff - p2Chk.totalEff) > 1e-6) {
  throw new Error('optFromGw2 ledger parity failed');
}

// 14b. Unfilled open slot in GW1 rejects cleanly instead of corrupting GW2 optimization
const openErr = S.optimizeFromStep(pool, initSq, 50, 2, gwi5, {
  mode: 'transfers',
  fromStep: 1,
  prefixMoves: [[], [], [], [], []],
  prefixPending: [[36], [], [], [], []],
  sellPrices: sellMap,
});
if (openErr.error !== 'open_slots_in_prefix' || openErr.plan !== null) {
  throw new Error('Expected open_slots_in_prefix error, got: ' + JSON.stringify(openErr));
}

// 14c. Manual GW1 transfers + optimize from GW2 with lock in GW3 & No-Hit suffix even after manual GW1 hit!
const noHitSuffix = S.optimizeFromStep(pool, initSq, 50, 1, gwi5, {
  mode: 'transfers',
  fromStep: 1,
  prefixMoves: [gw1Manual], // 2 moves with 1 FT -> 1 manual hit in GW1
  lockByStep: [[], [], [34], [], []],
  banByStep: [[], [24], [24], [24], [24]],
  sellPrices: sellMap,
  maxTotalHits: 0,
  useBench: true,
});
if (!noHitSuffix.plan || noHitSuffix.plan.weeks[0].hits !== 1 || noHitSuffix.plan.suffixHits !== 0) {
  throw new Error('Suffix No-Hit isolation failed: ' + JSON.stringify({ g1h: noHitSuffix.plan?.weeks[0]?.hits, sh: noHitSuffix.plan?.suffixHits }));
}
if (!noHitSuffix.plan.weeks[2].squad.includes(34)) throw new Error('GW3 lock failed when optimizing from GW2');
if (noHitSuffix.plan.weeks.slice(1).some(w => w.squad.includes(24))) throw new Error('GW2+ ban violated');

// 14d. Manual GW1 transfers + Free Hit in GW2 (GW3 must revert to post-GW1 squad, NOT pre-GW1 initSq!)
const fhAfterGw1 = S.optimizeFromStep(pool, initSq, 50, 2, gwi5, {
  mode: 'freehit',
  fromStep: 1,
  fhStep: 1,
  prefixMoves: [gw1Manual],
  sellPrices: sellMap,
  maxTotalHits: 0,
  useBench: true,
});
if (!fhAfterGw1.plan || fhAfterGw1.plan.weeks[0].moves.length !== 2 || fhAfterGw1.plan.weeks[1].chip !== 'freehit') {
  throw new Error('Free Hit after GW1 manual moves failed');
}
const postGw1Sq = fhAfterGw1.plan.weeks[0].squad;
const gw3DiffFromPostGw1 = fhAfterGw1.plan.weeks[2].squad.filter(id => !postGw1Sq.includes(id)).length;
if (gw3DiffFromPostGw1 !== fhAfterGw1.plan.weeks[2].moves.length) {
  throw new Error('GW2 FH after GW1 moves did not revert to post-GW1 squad in GW3');
}

// 14e. Manual GW1 transfers + Wildcard in GW2 (preserves GW1 moves + wcHoldPlan keeps GW1 moves)
const wcAfterGw1 = S.optimizeFromStep(pool, initSq, 50, 2, gwi5, {
  mode: 'wildcard',
  fromStep: 1,
  wcStep: 1,
  prefixMoves: [gw1Manual],
  sellPrices: sellMap,
  maxTotalHits: 1,
  useBench: true,
});
if (!wcAfterGw1.plan || wcAfterGw1.plan.weeks[0].moves.length !== 2 || wcAfterGw1.plan.weeks[1].chip !== 'wildcard' || !wcAfterGw1.plan.wcHoldPlan || wcAfterGw1.plan.wcHoldPlan.weeks[0].moves.length !== 2) {
  throw new Error('Wildcard after GW1 manual moves failed');
}

// 14f. Pre-existing GW1 Free Hit chip kept while optimizing GW2-GW5 transfers (GW2 must revert to initSq + preserved FTs!)
const trAfterGw1Fh = S.optimizeFromStep(pool, initSq, 50, 2, gwi5, {
  mode: 'transfers',
  fromStep: 1,
  prefixChip: fh0.chip,
  sellPrices: sellMap,
  maxTotalHits: 0,
  useBench: true,
});
if (!trAfterGw1Fh.plan || trAfterGw1Fh.plan.weeks[0].chip !== 'freehit' || trAfterGw1Fh.plan.weeks[1].ftBefore !== 2) {
  throw new Error('Optimizing from GW2 after GW1 Free Hit failed');
}
const gw2DiffFromInit = trAfterGw1Fh.plan.weeks[1].squad.filter(id => !initSq.includes(id)).length;
if (gw2DiffFromInit !== trAfterGw1Fh.plan.weeks[1].moves.length) {
  throw new Error('GW2 after kept GW1 Free Hit did not start from reverted initSq');
}

console.log(JSON.stringify({ ok: true, wcEff: wc.totalEff, wc0Eff: wc0.totalEff, wc1Eff: wc1.totalEff, fh0Eff: fh0.totalEff, fh1Eff: fh1.totalEff, trFrom2Eff: trFrom2.totalEff, optFromGw2Eff: p2.totalEff, holdEff: hold.totalEff, planEff: plan.totalEff, moves: plan.totalTransfers, hits: plan.totalHits, cappedMoves: capped.totalTransfers, chainGain: chain.totalEff - hold.totalEff, rbOffFt: rbOff.ftEnd, rbHighFt: rbHigh.ftEnd, lockUnmet: lockPlan.unmetConstraints.length, spBank: spOpt.bankEnd }));
"""
    res = subprocess.run(
        ["node", "-e", node_script, str(out_html)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout.strip())
    assert out["ok"] is True
    assert out["planEff"] > out["holdEff"]
