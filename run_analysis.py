"""Cross-platform entry point for software checks and optional full analysis."""
import argparse
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--full-project-root",
    type=Path,
    help="Optional project root containing data_raw and phase result directories.",
)
args = parser.parse_args()

subprocess.run(
    [sys.executable, "-m", "pytest", "-q", str(ROOT / "test_audit_checklist.py")],
    cwd=ROOT,
    check=True,
)
subprocess.run([sys.executable, str(ROOT / "example_audit_usage.py")], cwd=ROOT, check=True)

if args.full_project_root is None:
    print("Software tests and synthetic example completed. Use --full-project-root for the resource analyses.")
    raise SystemExit(0)

PROJECT = args.full_project_root.resolve()
required = [PROJECT / "data_raw", PROJECT / "phase3_baseline_generalization"]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit("Full analysis project root is missing: " + ", ".join(missing))
SCRIPT_DIR = PROJECT / "scripts"
if not SCRIPT_DIR.exists():
    raise SystemExit(
        "Full resource analysis expects the numbered scripts in PROJECT_ROOT/scripts. "
        "Copy the packaged numbered scripts there or use the archived project layout."
    )
SCRIPTS = [
    "23_phase5_dilimap_dose_trajectory.py",
    "31_human_primary_structure_split_bootstrap.py",
    "35_chemical_space_embedding.py",
    "36_reviewer_requested_diagnostics.py",
    "37_split_neighborhood_diagnostics.py",
    "40_tggates_repeated_measure_audit.py",
    "42_drugmatrix_within_resource_audit.py",
    "32_build_human_primary_main_figures.py",
    "43_build_drugmatrix_audit_figure.py",
    "28_build_supplementary_figures.py",
    "29_prepare_supplementary_tables.py",
    "34_build_manuscript_docx.py",
]

for script in SCRIPTS:
    print(f"[run] {script}", flush=True)
    subprocess.run([sys.executable, str(SCRIPT_DIR / script)], cwd=PROJECT, check=True)

node_script = SCRIPT_DIR / "30_build_supplementary_workbook.mjs"
if node_script.exists():
    subprocess.run(["node", str(node_script)], cwd=PROJECT, check=True)

