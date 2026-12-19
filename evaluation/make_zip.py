
import zipfile
from pathlib import Path

TA_NAME = "Mahmoud"            # TODO: your TA's name
GROUP = "G3"               # TODO: e.g. CS5,6
IDS = ["20236051", "20236125", "20236035", "20236112"]   # member 1, 2, 3, 4
REPORT = "evaluation/report/Soft_Computing_Project_Report.docx"

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".idea", ".vscode"}
SKIP_FILES = {"demo_model.npz"}

name = f"{TA_NAME}_{GROUP}_Project_{'_'.join(IDS)}"
zip_path = ROOT.parent / f"{name}.zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(ROOT.rglob("*")):
        parts = set(path.relative_to(ROOT).parts)
        if path.is_dir() or parts & SKIP_DIRS or path.name in SKIP_FILES:
            continue
        z.write(path, Path(name) / path.relative_to(ROOT))

print("created", zip_path)
if not (ROOT / REPORT).exists():
    print("WARNING: report not found at", REPORT)
