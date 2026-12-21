import json

import re

import shutil

import os

from pathlib import Path

import numpy as np

import yaml

ROOT = Path(__file__).resolve().parent.parent


PKG = Path(__file__).resolve().parent


def load_config(path=None):
    path = Path(path) if path else PKG / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def page_dirs(run_dir):
    manifest = Path(run_dir) / "render.json"
    if manifest.exists():
        return [Path(run_dir) / f"page_{p['page']}" for p in load_json(manifest)["pages"]
                if (Path(run_dir) / f"page_{p['page']}").is_dir()]
    return sorted((p for p in Path(run_dir).glob("page_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[1]))


def table_dirs(page_dir):
    return sorted(Path(page_dir).glob("table_*"), key=lambda p: int(p.name.split("_")[1]))


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.writing')
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, cls=_Encoder)
    temporary.replace(path)
    return path


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def norm_label(text):
    """Canonical key form of a printed label: uppercase, alphanumerics joined by underscores."""
    t = re.sub(r"[^A-Za-z0-9]+", "_", str(text).upper()).strip("_")
    return t


def clear_dir(path):
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

