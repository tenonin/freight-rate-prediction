"""Stage 5 - build reports/report.pdf from reports/report.html with Chrome or Edge.

Run from the project root:  python src/build_report.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

BROWSERS = ["msedge", "chrome", "google-chrome", "chromium",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
MODELS = {"Ridge Regression": "Ridge Regression", "LightGBM, slower and longer": "LightGBM (best of three settings)",
          "rate table (baseline)": "Rate table (baseline)", "ARIMA": "ARIMA",
          "exponential smoothing": "Exponential smoothing"}


def main():
    results = pd.read_csv("reports/model_comparison.csv", index_col="model")
    rows = []
    for name, label in MODELS.items():
        r = results.loc[name]
        cells = [f"${r[c]:.1f}" for c in ("May-Jun", "Jul-Aug", "Sep-Oct", "MAE")]
        cells += [f"{r['MAPE%']:.1f}%", f"${r['MAE new cities']:.1f}"]
        style = ' class="win"' if name == "Ridge Regression" else ""
        rows.append(f"<tr{style}><td>{label}</td>" + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>")
    page = Path("reports/report_filled.html").resolve()
    page.write_text(Path("reports/report.html").read_text(encoding="utf-8").replace("@@ROWS@@", "\n".join(rows)), encoding="utf-8")
    browser = next(path for path in map(shutil.which, BROWSERS) if path)
    output = Path("reports/report.pdf").resolve()
    try:
        output.unlink(missing_ok=True)
    except PermissionError:
        raise SystemExit("report.pdf is open in another program. Close it and run again.")
    # A separate profile, so a browser window that is already open does not take over the job.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                        f"--print-to-pdf={output}", page.as_uri()], check=True, capture_output=True, timeout=60)
    page.unlink()
    if not output.exists():
        raise SystemExit("The browser did not create the PDF.")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
