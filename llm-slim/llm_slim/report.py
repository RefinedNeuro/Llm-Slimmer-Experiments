"""Markdown summary report for a compression run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def _fmt_pct(x: float) -> str:
    return f"{x:.2f}%"


def write_report(
    output_dir: str,
    *,
    model_name: str,
    args: dict,
    phase_results: list[dict],
    validation_result: dict | None,
    perplexity_before: float | None,
    perplexity_after: float | None,
    sample_pairs: list[dict] | None,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append(f"# llm-slim compression report")
    lines.append("")
    lines.append(f"**Source model:** `{model_name}`")
    lines.append(f"**Output:** `{out}`")
    lines.append("")

    lines.append("## Settings")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(args, indent=2))
    lines.append("```")
    lines.append("")

    if phase_results:
        first = phase_results[0]
        last = phase_results[-1]
        before = first.get("params_before", 0)
        after = last.get("params_after", 0)
        ratio = before / after if after else float("inf")
        reduction = (1 - after / before) * 100 if before else 0.0
        lines.append("## Parameter summary")
        lines.append("")
        lines.append(f"- Original parameters: **{_fmt_int(before)}**")
        lines.append(f"- Compressed parameters: **{_fmt_int(after)}**")
        lines.append(f"- Compression ratio: **{ratio:.2f}×**")
        lines.append(f"- Total reduction: **{_fmt_pct(reduction)}**")
        lines.append("")

    lines.append("## Per-phase changes")
    lines.append("")
    for r in phase_results:
        name = r.get("phase", "unknown")
        lines.append(f"### {name}")
        keep = {k: v for k, v in r.items() if k not in ("bi_scores", "details", "rows")}
        lines.append("```json")
        lines.append(json.dumps(keep, indent=2, default=str))
        lines.append("```")
        lines.append("")

    if perplexity_before is not None or perplexity_after is not None:
        lines.append("## Perplexity")
        lines.append("")
        lines.append(f"- Before: `{perplexity_before}`")
        lines.append(f"- After:  `{perplexity_after}`")
        lines.append("")

    if validation_result is not None:
        lines.append("## ROUGE-L vs reference outputs")
        lines.append("")
        lines.append(f"- Mean ROUGE-L: **{validation_result['mean_rouge_l']:.3f}**")
        lines.append(f"- Min ROUGE-L:  **{validation_result['min_rouge_l']:.3f}**")
        lines.append(f"- Warnings (< {validation_result['rouge_threshold']}): "
                     f"**{validation_result['n_warnings']}**")
        lines.append("")

    if sample_pairs:
        lines.append("## Side-by-side samples")
        lines.append("")
        for pair in sample_pairs:
            lines.append(f"**Prompt:** {pair['prompt']}")
            lines.append("")
            lines.append("**Original:**")
            lines.append("")
            lines.append("```")
            lines.append(pair["reference"][:1000])
            lines.append("```")
            lines.append("")
            lines.append("**Compressed:**")
            lines.append("")
            lines.append("```")
            lines.append(pair["hypothesis"][:1000])
            lines.append("```")
            lines.append("")
            lines.append(f"ROUGE-L: `{pair['rouge_l']:.3f}`")
            lines.append("")
            lines.append("---")
            lines.append("")

    path = out / "compression_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    # Also dump the full structured log for later analysis.
    full_log = {
        "model": model_name,
        "args": args,
        "phase_results": phase_results,
        "validation_summary": {
            k: v for k, v in (validation_result or {}).items() if k != "rows"
        } if validation_result else None,
        "perplexity_before": perplexity_before,
        "perplexity_after": perplexity_after,
    }
    (out / "compression_log.json").write_text(json.dumps(full_log, indent=2, default=str))
    return path
