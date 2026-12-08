"""Pinned experimental CEMP exports and the separate predicted-property library."""
from pathlib import Path

from optimil2.data.raw.download import download_file, write_manifest
from optimil2.paths import RAW_IL

RELEASE = "2026-12-07"
BASE = "https://cleanenergymaterials.cn/ionic_liquid/"
PURE = "ILThermo_Total_accepted_best.xlsx"
MIXTURES = "ILThermo_Mixtures_full_20260616.zip"
PREDICTED = "IL_ML_data.xlsx"
CHECKSUM = {
    PURE: "da952ee34e92e45f841abc08c8f59c36b20dc7f2ed9033016fa9d3a4fb075409",
    MIXTURES: "3c4639214b46c07425757a754e6b2143bda3c88310d877970e87175af8e91d2a",
    PREDICTED: "cf82dc6b077a116cc723cf8cde951ab5faaba75a34407040ebf05d9947d34409",
}


def download_cemp(out: Path = RAW_IL):
    for folder, names in (("cemp", [PURE, MIXTURES]), ("cemp_ml", [PREDICTED])):
        dest = out / folder / RELEASE
        for name in names:
            download_file(BASE + name, dest / name, expected=CHECKSUM[name])
        write_manifest(dest, folder, {name: BASE + name for name in names})
