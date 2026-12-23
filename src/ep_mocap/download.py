"""Stage 0 - download raw C3D files from two independent capture systems.

Every file is checked against the MD5 that figshare publishes, and a manifest
(data/raw/manifest.csv) records source, license, size and checksum, so a rerun
only fetches what is missing or corrupted.

Sources
- driveline: Boddy K (2018) "C3D Files - Initial Biomechanics" (figshare 6363518) and
  "C3D Files - Post Training" (figshare 6363569). Baseball pitchers. CC BY 4.0.
- ozkaya: Ozkaya G et al. (2018) Sci Data 5:180272, figshare collection 4017808.
  Novice overarm throwing, 200 Hz markers. CC0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
API = "https://api.figshare.com/v2/articles/{}"

DRIVELINE_ITEMS = {6363518: "initial", 6363569: "post"}
OZKAYA_C3D_ITEMS = {1: 5943103, 2: 5943097}  # subject -> figshare item (more subjects: see README)
OZKAYA_TRIALINFO = 5943289


def _json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode())


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, md5: str, tries: int = 4) -> None:
    if dest.exists() and _md5(dest) == md5:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            if _md5(tmp) != md5:
                raise IOError(f"checksum mismatch for {dest.name}")
            tmp.rename(dest)
            return
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def plan(ozkaya_subjects: list[int]) -> list[dict]:
    jobs = []
    for item, phase in DRIVELINE_ITEMS.items():
        meta = _json(API.format(item))
        for f in meta["files"]:
            jobs.append({"source": "driveline", "item": item, "phase": phase, "name": f["name"],
                         "url": f["download_url"], "md5": f["computed_md5"], "bytes": f["size"],
                         "license": "CC BY 4.0", "dest": str(RAW / "driveline" / phase / f["name"])})
    for subj in ozkaya_subjects:
        meta = _json(API.format(OZKAYA_C3D_ITEMS[subj]))
        for f in meta["files"]:
            jobs.append({"source": "ozkaya", "item": OZKAYA_C3D_ITEMS[subj], "phase": f"S{subj}",
                         "name": f["name"], "url": f["download_url"], "md5": f["computed_md5"],
                         "bytes": f["size"], "license": "CC0",
                         "dest": str(RAW / "ozkaya" / "archives" / f["name"])})
    meta = _json(API.format(OZKAYA_TRIALINFO))
    f = meta["files"][0]
    jobs.append({"source": "ozkaya", "item": OZKAYA_TRIALINFO, "phase": "trialinfo", "name": f["name"],
                 "url": f["download_url"], "md5": f["computed_md5"], "bytes": f["size"],
                 "license": "CC0", "dest": str(RAW / "ozkaya" / f["name"])})
    return jobs


def extract_ozkaya() -> None:
    """Unpack each subject archive (RAR) once, into data/raw/ozkaya/c3d/."""
    out = RAW / "ozkaya" / "c3d"
    for arc in sorted((RAW / "ozkaya" / "archives").glob("*.rar")):
        flag = out / f".{arc.stem}.done"
        if flag.exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unar", "-q", "-f", "-o", str(out), str(arc)], check=True)
        flag.touch()


def main(ozkaya_subjects: list[int], workers: int = 6) -> pd.DataFrame:
    jobs = plan(ozkaya_subjects)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _fetch(j["url"], Path(j["dest"]), j["md5"]), jobs))
    extract_ozkaya()
    man = pd.DataFrame(jobs).drop(columns="url")
    man["dest"] = man["dest"].str.replace(str(ROOT) + "/", "", regex=False)
    man.to_csv(RAW / "manifest.csv", index=False)
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ozkaya-subjects", type=int, nargs="*", default=[1, 2])
    a = ap.parse_args()
    m = main(a.ozkaya_subjects)
    print(m.groupby("source").agg(files=("name", "size"), mb=("bytes", lambda b: round(b.sum() / 1e6))))
