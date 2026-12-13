"""Download the public raw data used by the paper into data/raw/ (see DATA.md). Run from the release root:
python download_data.py [--senseurcity]   (SensEURCity is 4.9 GB and is only fetched with the flag)"""
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"
UCI = {
    "airquality": "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
    "superconductivity": "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
    "ctslices": "https://archive.ics.uci.edu/static/public/206/relative+location+of+ct+slices+on+axial+axis.zip",
    "gasdrift_conc": "https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip",
}
INTEL = ["http://db.csail.mit.edu/labdata/data.txt.gz", "http://db.csail.mit.edu/labdata/mote_locs.txt"]
SENSEURCITY = "https://zenodo.org/api/records/7669644/files/senseurcity_data_v02.zip/content"


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def unzip_flat(zf, out):
    """Extract every file of zf (including nested zips) into out, without directories."""
    with zipfile.ZipFile(zf) as z:
        for n in z.namelist():
            if n.endswith("/"):
                continue
            data = z.read(n)
            name = Path(n).name
            if name.endswith(".zip"):
                tmp = out / name
                tmp.write_bytes(data)
                unzip_flat(tmp, out)
                tmp.unlink()
            else:
                (out / name).write_bytes(data)


for name, url in UCI.items():
    out = RAW / name
    unzip_flat(fetch(url, out / "download.zip"), out)
for url in INTEL:
    fetch(url, RAW / "intellab" / url.rsplit("/", 1)[1])
if "--senseurcity" in sys.argv:
    z = fetch(SENSEURCITY, RAW / "senseurcity" / "senseurcity_data_v02.zip")
    with zipfile.ZipFile(z) as f:
        f.extractall(RAW / "senseurcity")
print("done; check file names against DATA.md and data_sha256_author.txt")
