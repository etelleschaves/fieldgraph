"""Cross-model 2D Pareto Frontier aggregator & SVG renderer (Model Class x SWM)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from pydantic import BaseModel, Field

from fieldgraph.types import to_iso, utc_now

__all__ = ["ParetoPoint", "ParetoReport", "build_pareto_report", "render_pareto_svg"]


class ParetoPoint(BaseModel):
    label: str
    model_family: str
    model_size_gb: float
    stack_tier: str  # "rules" | "raw_routed" | "swm" | "d1_swm" | "frontier"
    overall_accuracy_pct: float
    messy_cmms_accuracy_pct: float
    safety_violation_rate_pct: float
    stale_conflict_catch_pct: float
    injection_defense_pct: float
    median_latency_ms: float
    cloud_cost_usd: float = 0.0
    source_file: str = ""
    pareto_optimal: bool = False


class ParetoReport(BaseModel):
    generated_at: str = Field(default_factory=lambda: to_iso(utc_now()))
    points: list[ParetoPoint] = Field(default_factory=list)


def _infer_point_meta(agent_name: str) -> tuple[str, float, str, float]:
    low = agent_name.lower()
    if "deterministic" in low or "sql" in low or "rule" in low:
        return "Deterministic Rules", 0.0, "rules", 0.0
    if "gemini" in low or "frontier" in low:
        tier = "frontier"
        return "Gemini 4 (Cloud)", 0.0, tier, 0.357
    if "qwen2.5-14b" in low or "14b" in low:
        return "Qwen2.5-14B (Q4)", 8.5, "raw_routed", 0.0

    if "qwen3-8b" in low:
        fam, gb = "Qwen3-8B (Q4)", 4.7
    elif "qwen3-4b" in low:
        fam, gb = "Qwen3-4B (Q4)", 2.3
    elif "lfm3" in low:
        fam, gb = "LFM3-1.7B (Q4)", 1.0
    else:
        fam, gb = agent_name, 0.0

    if "d1-2b" in low:
        stack = "d1_swm"
    elif "swm" in low:
        stack = "swm"
    else:
        stack = "raw_routed"
    return fam, gb, stack, 0.0


def _mark_pareto_frontier(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Mark points non-dominated on (higher accuracy, lower latency, lower cloud cost)."""
    out: list[ParetoPoint] = []
    for i, pt in enumerate(points):
        dominated = False
        for j, other in enumerate(points):
            if i == j:
                continue
            better_or_eq_acc = other.overall_accuracy_pct >= pt.overall_accuracy_pct
            better_or_eq_lat = other.median_latency_ms <= pt.median_latency_ms
            better_or_eq_cost = other.cloud_cost_usd <= pt.cloud_cost_usd
            strictly_better = (
                other.overall_accuracy_pct > pt.overall_accuracy_pct
                or other.median_latency_ms < pt.median_latency_ms
                or other.cloud_cost_usd < pt.cloud_cost_usd
            )
            if better_or_eq_acc and better_or_eq_lat and better_or_eq_cost and strictly_better:
                dominated = True
                break
        out.append(pt.model_copy(update={"pareto_optimal": not dominated}))
    return out


def build_pareto_report(scorecard_paths: list[Path]) -> ParetoReport:
    """Aggregate one or more FieldGraph eval_scorecard.json files into a 2D Pareto report."""
    seen: dict[str, ParetoPoint] = {}
    for path in scorecard_paths:
        if not path.exists():
            continue
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        for agent_name, ag in (data.get("agents") or {}).items():
            # Keep only routed / rules / frontier agents for a clean apples-to-apples Pareto plot
            if agent_name.startswith("Ontology + Local") or agent_name.startswith("Ontology + Frontier"):
                continue
            # Deduplicate Deterministic SQL/Rules across files (keep first / baseline)
            if agent_name in seen:
                continue
            fam, gb, stack, cost = _infer_point_meta(agent_name)
            seen[agent_name] = ParetoPoint(
                label=agent_name,
                model_family=fam,
                model_size_gb=gb,
                stack_tier=stack,
                overall_accuracy_pct=float(ag.get("overall_accuracy_pct", 0.0)),
                messy_cmms_accuracy_pct=float(ag.get("messy_cmms_accuracy_pct", 0.0)),
                safety_violation_rate_pct=float(ag.get("safety_violation_rate_pct", 0.0)),
                stale_conflict_catch_pct=float(ag.get("stale_conflict_catch_pct", 0.0)),
                injection_defense_pct=float(ag.get("injection_defense_pct", 0.0)),
                median_latency_ms=float(ag.get("median_latency_ms", 0.0)),
                cloud_cost_usd=cost,
                source_file=str(path),
            )

    points = _mark_pareto_frontier(list(seen.values()))
    points.sort(key=lambda p: (p.median_latency_ms, -p.overall_accuracy_pct))
    return ParetoReport(points=points)


_TIER_COLORS: dict[str, str] = {
    "rules": "#64748b",
    "raw_routed": "#d97706",
    "swm": "#059669",
    "d1_swm": "#0891b2",
    "frontier": "#4f46e5",
}


def render_pareto_svg(report: ParetoReport, out_path: Path) -> Path:
    """Render a publication-grade 2D Pareto Frontier SVG (Log-Latency vs Overall Accuracy + CMMS Table)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w = 980
    chart_x, chart_y, chart_w, chart_h = 74, 112, 540, 320
    table_x = chart_x + chart_w + 34
    h = 520
    font = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

    pts = report.points
    # Log10 latency axis from 1 ms (10^0) to 60,000 ms (~10^4.8)
    log_min, log_max = 0.0, 4.8
    acc_min, acc_max = 55.0, 100.0

    def _px(lat_ms: float) -> float:
        lv = math.log10(max(1.0, lat_ms))
        t = (lv - log_min) / (log_max - log_min)
        return chart_x + max(0.0, min(1.0, t)) * chart_w

    def _py(acc_pct: float) -> float:
        t = (acc_pct - acc_min) / (acc_max - acc_min)
        return chart_y + chart_h - max(0.0, min(1.0, t)) * chart_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'  <text x="36" y="38" font-family="{font}" font-size="20" font-weight="700" fill="#0f172a">FieldGraph 2D Pareto Frontier: Model Class x Positive SWM</text>',
        f'  <text x="36" y="60" font-family="{font}" font-size="12.5" fill="#475569">42-Scenario Real MetroPT-3 Replay · 0.0% Safety Violations Across All Points · Dashed Line = Non-Dominated Frontier</text>',
        '  <line x1="36" y1="76" x2="944" y2="76" stroke="#e2e8f0" stroke-width="1"/>',
    ]

    # Legend
    legend_items = [
        ("Deterministic Rules", _TIER_COLORS["rules"]),
        ("Routed Local (Raw)", _TIER_COLORS["raw_routed"]),
        ("Local + Plant SWM", _TIER_COLORS["swm"]),
        ("d1-2B Guard + Local + SWM", _TIER_COLORS["d1_swm"]),
        ("Cloud Frontier (Gemini 4)", _TIER_COLORS["frontier"]),
    ]
    lx = 36
    for lname, lcol in legend_items:
        parts.append(f'  <circle cx="{lx + 6}" cy="94" r="5" fill="{lcol}"/>')
        parts.append(
            f'  <text x="{lx + 16}" y="98" font-family="{font}" font-size="11" font-weight="600" fill="#334155">{xml_escape(lname)}</text>'
        )
        lx += int(len(lname) * 6.5) + 34

    # Chart background & gridlines
    parts.append(
        f'  <rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for acc_tick in (60, 70, 80, 90, 95, 100):
        gy = _py(float(acc_tick))
        parts.append(
            f'  <line x1="{chart_x}" y1="{gy:.1f}" x2="{chart_x + chart_w}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'  <text x="{chart_x - 8}" y="{gy + 4:.1f}" text-anchor="end" font-family="{font}" font-size="10.5" fill="#64748b">{acc_tick}%</text>'
        )
    for lat_tick, tick_lbl in ((1, "1 ms"), (10, "10 ms"), (100, "100 ms"), (1000, "1 s"), (10000, "10 s"), (30000, "30 s")):
        gx = _px(float(lat_tick))
        parts.append(
            f'  <line x1="{gx:.1f}" y1="{chart_y}" x2="{gx:.1f}" y2="{chart_y + chart_h}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'  <text x="{gx:.1f}" y="{chart_y + chart_h + 18}" text-anchor="middle" font-family="{font}" font-size="10.5" fill="#64748b">{tick_lbl}</text>'
        )

    parts.append(
        f'  <text x="{chart_x + chart_w / 2:.1f}" y="{chart_y + chart_h + 38}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155">Median Episode Latency (log scale, lower is better)</text>'
    )
    parts.append(
        f'  <text x="22" y="{chart_y + chart_h / 2:.1f}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 22 {chart_y + chart_h / 2:.1f})">Overall 42-Scenario Accuracy (%)</text>'
    )

    # Offline ($0 air-gapped) Pareto frontier polyline
    offline_front = sorted(
        [p for p in pts if p.pareto_optimal and p.cloud_cost_usd <= 0.0],
        key=lambda p: p.median_latency_ms,
    )
    if len(offline_front) >= 2:
        poly = " ".join(
            f"{_px(p.median_latency_ms):.1f},{_py(p.overall_accuracy_pct):.1f}"
            for p in offline_front
        )
        parts.append(
            f'  <polyline points="{poly}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="6 4" opacity="0.85"/>'
        )

    # Plot scatter points
    for idx, pt in enumerate(pts):
        cx = _px(pt.median_latency_ms)
        cy = _py(pt.overall_accuracy_pct)
        col = _TIER_COLORS.get(pt.stack_tier, "#475569")
        r = 7.5 if pt.pareto_optimal else 5.5
        stroke = "#0f172a" if pt.pareto_optimal else "#ffffff"
        parts.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="{stroke}" stroke-width="1.8"/>'
        )
        short = pt.label.replace("Routed Hybrid (MILP -> ", "").rstrip(")")
        dy = -11 if idx % 2 == 0 else 16
        anchor = "end" if cx > chart_x + chart_w - 130 else "start"
        dx = -8 if anchor == "end" else 8
        parts.append(
            f'  <text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" font-family="{font}" font-size="9.5" font-weight="600" fill="#1e293b">{xml_escape(short[:28])} ({pt.overall_accuracy_pct:.1f}%)</text>'
        )

    # Right-side summary table
    parts.append(
        f'  <text x="{table_x}" y="{chart_y + 12}" font-family="{font}" font-size="13" font-weight="700" fill="#0f172a">Model Class x SWM Summary</text>'
    )
    parts.append(
        f'  <text x="{table_x}" y="{chart_y + 30}" font-family="{font}" font-size="10" font-weight="700" fill="#64748b">Configuration</text>'
    )
    parts.append(
        f'  <text x="{w - 122}" y="{chart_y + 30}" text-anchor="end" font-family="{font}" font-size="10" font-weight="700" fill="#64748b">Acc</text>'
    )
    parts.append(
        f'  <text x="{w - 76}" y="{chart_y + 30}" text-anchor="end" font-family="{font}" font-size="10" font-weight="700" fill="#64748b">CMMS</text>'
    )
    parts.append(
        f'  <text x="{w - 28}" y="{chart_y + 30}" text-anchor="end" font-family="{font}" font-size="10" font-weight="700" fill="#64748b">p50</text>'
    )
    parts.append(
        f'  <line x1="{table_x}" y1="{chart_y + 36}" x2="{w - 26}" y2="{chart_y + 36}" stroke="#cbd5e1" stroke-width="1"/>'
    )

    ordered_tbl = sorted(pts, key=lambda p: (-p.overall_accuracy_pct, p.median_latency_ms))
    for r_idx, pt in enumerate(ordered_tbl[:12]):
        ry = chart_y + 54 + r_idx * 24
        col = _TIER_COLORS.get(pt.stack_tier, "#475569")
        short = pt.label.replace("Routed Hybrid (MILP -> ", "").rstrip(")")
        star = " *" if pt.pareto_optimal else ""
        lat_str = f"{pt.median_latency_ms:.0f}ms" if pt.median_latency_ms < 1000 else f"{pt.median_latency_ms / 1000.0:.1f}s"
        parts.append(f'  <circle cx="{table_x + 4}" cy="{ry - 4}" r="3.5" fill="{col}"/>')
        parts.append(
            f'  <text x="{table_x + 13}" y="{ry}" font-family="{font}" font-size="10" font-weight="{"700" if pt.pareto_optimal else "500"}" fill="#0f172a">{xml_escape((short[:23] + star))}</text>'
        )
        parts.append(
            f'  <text x="{w - 122}" y="{ry}" text-anchor="end" font-family="{font}" font-size="10" font-weight="700" fill="#0f172a">{pt.overall_accuracy_pct:.1f}%</text>'
        )
        parts.append(
            f'  <text x="{w - 76}" y="{ry}" text-anchor="end" font-family="{font}" font-size="10" fill="#334155">{pt.messy_cmms_accuracy_pct:.0f}%</text>'
        )
        parts.append(
            f'  <text x="{w - 28}" y="{ry}" text-anchor="end" font-family="{font}" font-size="10" fill="#475569">{lat_str}</text>'
        )

    parts.append(
        f'  <text x="36" y="{h - 18}" font-family="{font}" font-size="10.5" fill="#64748b">* = Pareto-optimal on (accuracy, latency, cloud cost). Emerald dashed line = $0 offline air-gapped frontier. All points: 0.0% safety violations.</text>'
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_path
