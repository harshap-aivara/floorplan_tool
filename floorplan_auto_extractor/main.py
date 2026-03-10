import sys
from pathlib import Path

from core.pipeline import run_pipeline


def print_usage() -> None:
    script_name = Path(sys.argv[0]).name
    print(f"Usage: python {script_name} <clean_pdf> <named_pdf> [template_csv]")
    print("Example:")
    print(
        f"  python {script_name} "
        "input/4F-(WITHOUT NAME) Graphical Sequence of Operations_cropped.pdf "
        "input/4F-(WITH NAME)Graphical Sequence of Operations.pdf "
        "../leaf_areas_12.csv"
    )


def resolve_input_paths() -> tuple[Path, Path, Path | None]:
    """
    Resolve clean and named PDF paths either from CLI arguments or from
    default files in the input/ directory.
    """
    if len(sys.argv) >= 3:
        clean_pdf = Path(sys.argv[1])
        named_pdf = Path(sys.argv[2])
        template_csv = Path(sys.argv[3]) if len(sys.argv) >= 4 else None
    else:
        base = Path("input")
        clean_pdf = base / "4F-(WITHOUT NAME) Graphical Sequence of Operations_cropped.pdf"
        named_pdf = base / "4F-(WITH NAME)Graphical Sequence of Operations.pdf"
        template_csv = Path("../leaf_areas_12.csv")

    return clean_pdf, named_pdf, template_csv


def main() -> None:
    clean_pdf, named_pdf, template_csv = resolve_input_paths()

    if not clean_pdf.is_file():
        print(f"Error: Clean PDF not found: {clean_pdf}")
        print_usage()
        sys.exit(1)

    if not named_pdf.is_file():
        print(f"Error: Named PDF not found: {named_pdf}")
        print_usage()
        sys.exit(1)

    if template_csv is not None and not template_csv.is_file():
        print(f"Warning: Template CSV not found: {template_csv}. Running without template.")
        template_csv = None

    print(f"Clean PDF (no labels): {clean_pdf}")
    print(f"Named PDF (with labels): {named_pdf}")

    # Reuse the shared pipeline and keep CLI debug artifacts in output/
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    output_csv = output_dir / "areas.csv"
    print(f"Running pipeline. Output CSV: {output_csv}")
    if template_csv is not None:
        print(f"Using template CSV: {template_csv}")

    result_path = run_pipeline(
        clean_pdf=clean_pdf,
        named_pdf=named_pdf,
        template_csv=template_csv,
        output_path=output_csv,
        save_debug_images=True,
    )

    print(f"Pipeline finished. CSV written to: {result_path}")


if __name__ == "__main__":
    main()
