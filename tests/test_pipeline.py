"""End-to-end smoke test on synthetic M5-format data: forecast -> optimize -> sensitivity -> plots -> README."""

import json
import subprocess
import sys
from pathlib import Path

from inventory_opt import forecast, optimize, plots, sensitivity, synthetic

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline(tmp_path):
    data, out, figs = tmp_path / "data", tmp_path / "outputs", tmp_path / "figures"
    synthetic.main(["--out", str(data), "--items", "12", "--stores", "2"])
    forecast.main(["--data-dir", str(data), "--out", str(out), "--history-days", "500",
                   "--cv-folds", "1", "--rounds", "40", "--threads", "1"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["series"] == 24
    assert metrics["holdout_wrmsse_lgbm"] > 0

    optimize.main(["--forecasts", str(out / "forecasts.csv"), "--out", str(out), "--time-limit", "3"])
    summary = json.loads((out / "optimization_summary.json").read_text())
    assert summary["stores"] == 2
    assert 0 <= summary["optimized_fill_rate"] <= 1

    sensitivity.main(["--forecasts", str(out / "forecasts.csv"), "--out", str(out),
                      "--max-items", "8", "--time-limit", "2"])
    assert (out / "sensitivity.csv").exists()

    plots.main(["--outputs", str(out), "--figures", str(figs)])
    assert len(json.loads((figs / "index.json").read_text())) == 5

    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- RESULTS:START -->\nPLACEHOLDER\n<!-- RESULTS:END -->\ny\n")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "update_readme.py"), "--outputs", str(out),
                    "--readme", str(readme)], check=True)
    text = readme.read_text()
    assert "PLACEHOLDER" not in text and "WRMSSE" in text
