"""
Analyse one or more document images from the command line.

    python analyze.py path/to/document.jpg
    python analyze.py doc1.jpg doc2.jpg --save-images out/
    python analyze.py document.jpg --json report.json
    python analyze.py samples/            # every .jpg/.png in a folder (and its subfolders)

Only needs requirements-web.txt (no PyTorch).
"""
import argparse
import base64
import json
import os
import sys

from docuguard.analyzer import DocuGuard


IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def expand(paths):
    """Turn folders into the sorted list of images inside them (works the same on Windows, macOS and Linux)."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in sorted(os.walk(p)):
                out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(IMAGE_EXT)]
        elif os.path.isfile(p):
            out.append(p)
        else:
            sys.exit(f"error: no such file or folder: {p}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Check scanned documents for invisible forgeries.")
    ap.add_argument("images", nargs="+", help="image file(s) or folder(s) to analyse (JPG or PNG)")
    ap.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
                    help="folder with the trained models (default: ./models)")
    ap.add_argument("--no-ocr", action="store_true", help="skip text reading and arithmetic checks (faster)")
    ap.add_argument("--save-images", metavar="DIR", help="save the annotated page, heatmap and other maps here")
    ap.add_argument("--json", metavar="FILE", help="write the full report(s) to a JSON file")
    args = ap.parse_args()

    dg = DocuGuard(args.models)
    reports = {}
    paths = expand(args.images)
    if not paths:
        ap.error("no images found")
    for path in paths:
        report = dg.analyze_file(path, use_ocr=not args.no_ocr, images=bool(args.save_images))
        print(f"\n=== {path}")
        print(f"Verdict: {report['verdict']}  (tamper probability {report['tamper_probability']}%, "
              f"{report['seconds']} s)")
        print(report["summary"])
        for f in report["findings"]:
            print(f"\n- {f['title']}: {f['how']}")
            for e in f["evidence"]:
                print("    *", e)
        if report.get("note"):
            print("\nNote:", report["note"])

        images = report.pop("images", None)
        if images:
            stem = os.path.splitext(os.path.basename(path))[0]
            os.makedirs(args.save_images, exist_ok=True)
            for name, b64 in images.items():
                out = os.path.join(args.save_images, f"{stem}_{name}.jpg")
                with open(out, "wb") as fh:
                    fh.write(base64.b64decode(b64))
            print(f"\nImages saved to {args.save_images}/")
        reports[path] = report

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(reports, fh, indent=2)
        print(f"\nReport written to {args.json}")


if __name__ == "__main__":
    sys.exit(main())
