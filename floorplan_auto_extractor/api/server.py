from __future__ import annotations

from pathlib import Path
import shutil
import uuid
from zipfile import ZipFile

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from core.pipeline import run_pipeline


app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_ROOT = BASE_DIR / "temp"
TEMP_ROOT.mkdir(exist_ok=True)


def _cleanup_temp_dir(temp_dir: Path) -> None:
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/process-floorplan")
async def process_floorplan(
    background_tasks: BackgroundTasks,
    clean_pdf: UploadFile = File(...),
    named_pdf: UploadFile = File(...),
    template_csv: UploadFile = File(...),
):
    """
    Run the synchronous floorplan extraction pipeline on three uploaded files:

    - clean_pdf: unlabeled floorplan PDF
    - named_pdf: labeled floorplan PDF
    - template_csv: template CSV used as the ground-truth area list
    """
    # Per-request temp directory under temp/
    request_id = uuid.uuid4().hex
    temp_dir = TEMP_ROOT / request_id
    temp_dir.mkdir(parents=True, exist_ok=True)

    clean_path = temp_dir / "clean.pdf"
    named_path = temp_dir / "named.pdf"
    template_path = temp_dir / "template.csv"
    output_path = temp_dir / "output.csv"

    try:
        # Persist uploaded files to disk
        clean_path.write_bytes(await clean_pdf.read())
        named_path.write_bytes(await named_pdf.read())
        template_path.write_bytes(await template_csv.read())

        # Run deterministic pipeline
        result_path_str = run_pipeline(
            clean_pdf=clean_path,
            named_pdf=named_path,
            template_csv=template_path,
            output_path=output_path,
            save_debug_images=False,
        )
        result_path = Path(result_path_str)

        if not result_path.is_file():
            raise HTTPException(status_code=500, detail="Output CSV not generated")

        # Bundle CSV and analytics (if present) into a single zip archive.
        analytics_path = result_path.with_name("analytics.json")
        zip_path = temp_dir / "results.zip"

        with ZipFile(zip_path, "w") as zf:
            zf.write(result_path, arcname="areas_result.csv")
            if analytics_path.is_file():
                zf.write(analytics_path, arcname="analytics.json")

        # Schedule cleanup after response is sent
        background_tasks.add_task(_cleanup_temp_dir, temp_dir)

        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename="floorplan_results.zip",
        )
    except HTTPException:
        background_tasks.add_task(_cleanup_temp_dir, temp_dir)
        raise
    except Exception as exc:  # noqa: BLE001
        background_tasks.add_task(_cleanup_temp_dir, temp_dir)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

