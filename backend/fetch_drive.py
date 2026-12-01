"""Download the supplied project's public Drive photos into this workspace."""

import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
FOLDERS = {
    "rd6/good": "1e4cJIPa9h_w8ELhAvFTulacjvh2pB_Tu",
    "rd6/bad": "1F69J38Bl1abxSL85yJnUyj7F3lOLg-A_",
    "rd6/mixed": "1WQO5tvhI7h9oJsmidXlx7Wj45g_QhFAb",
    "kdml105/good": "1g54Km_nN-xOnpxY4C8hBgJWfq86nRXFT",
    "kdml105/bad": "1paKgBClQHTV6q9mWnRmAbcEHGkAUTlFO",
    "kdml105/mixed": "1mcVGD_nzET2CeRggcmshRDyJOJHyDjkO",
}


def download(entry):
    category, file_id, name = entry
    suffix = Path(name).suffix.lower()
    path = ROOT / "data" / "original" / category / f"{file_id}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(suffix + ".part")
    if not path.exists():
        result = subprocess.run(
            ["curl.exe", "-fLsS", "--retry", "1", "--max-time", "35",
             "-o", str(partial),
             f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"],
            capture_output=True,
        )
        if result.returncode:
            partial.unlink(missing_ok=True)
            return category, file_id, name, "", "download_failed"
        partial.replace(path)
    try:
        with Image.open(path) as picture:
            picture.verify()
        status = "ok"
    except (OSError, ValueError):
        with path.open("rb") as handle:
            header = handle.read(32)
        status = "heic" if suffix == ".heic" and header[4:8] == b"ftyp" else "invalid"
        if status == "invalid":
            path.unlink(missing_ok=True)
    return category, file_id, name, path.relative_to(ROOT).as_posix(), status


if __name__ == "__main__":
    entries = []
    for category, folder in FOLDERS.items():
        html = (ROOT / ".runtime" / f"{folder}.html").read_text(encoding="utf-8")
        pattern = r'<a\b[^>]*href="https://drive.google.com/file/d/([\w-]+)/[^"]*"[^>]*>(.*?)</a>'
        for file_id, body in re.findall(pattern, html, re.S):
            name = unescape(re.sub("<[^>]+>", " ", body)).strip()
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}:
                entries.append((category, file_id, name))
    with (ROOT / "data" / "manifest.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("category", "id", "name", "path", "status"))
        with ThreadPoolExecutor(max_workers=12) as pool:
            for index, row in enumerate(pool.map(download, entries), 1):
                writer.writerow(row)
                output.flush()
                if index % 100 == 0:
                    print(f"{index}/{len(entries)}", flush=True)
