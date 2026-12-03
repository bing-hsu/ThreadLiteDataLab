"""Private persistence steps for trusted, version-checked estimator artifacts."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform

import pandas as pd


def _save_model(model, directory, filename):
    """Serialize one object before writing, preserving an existing file on pickle failure."""
    path = _model_file_path(directory, filename)
    payload = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)

    return path


def _model_file_path(directory, filename):
    """Require a .pkl filename directly within the caller-supplied directory."""
    filename = Path(filename)
    if filename.name != str(filename) or filename.suffix != ".pkl":
        raise ValueError("filename must be a .pkl file name without directory components.")

    return Path(directory) / filename


def _save_engine(engine, directory):
    """Write separate strategy files, then their manifest; return artifact paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    specifications, paths = _write_strategies(engine.strategies, directory)
    manifest = _engine_manifest(engine, specifications)
    paths["manifest"] = _write_manifest(manifest, directory)

    return paths


def _load_engine_state(directory):
    """Read verified state for AnalysisEngine construction without fitting."""
    directory = Path(directory)
    manifest = _read_manifest(directory)
    _validate_manifest_version(manifest)

    strategies = _read_strategies(manifest["strategies"], directory)
    return {
        "strategies": strategies,
        "encoding_map": pd.DataFrame(manifest["encoding_map"]),
        "supported_horizon": manifest["supported_horizon"],
        "domains": manifest["domains"],
        "minimum_survival": manifest["minimum_survival"],
    }


def _artifact_versions():
    dependencies = ("lifelines", "numpy", "pandas", "scipy")
    return {"python": platform.python_version(), **{name: version(name) for name in dependencies}}


def _engine_manifest(engine, strategies):
    return {
        "format_version": 1,
        "supported_horizon": engine.supported_horizon,
        "minimum_survival": engine.minimum_survival,
        "domains": engine.domains,
        "encoding_map": json.loads(engine.encoding_map.to_json(orient="records")),
        "versions": _artifact_versions(),
        "strategies": strategies,
    }


def _write_strategies(strategies, directory):
    specifications, paths = {}, {}
    for name, adapter in strategies.items():
        payload = pickle.dumps(adapter, protocol=pickle.HIGHEST_PROTOCOL)
        filename = f"{name}.pkl"
        path = directory / filename
        path.write_bytes(payload)

        specifications[name] = {"filename": filename, "sha256": hashlib.sha256(payload).hexdigest()}
        paths[name] = path

    return specifications, paths


def _write_manifest(manifest, directory):
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def _read_manifest(directory):
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def _validate_manifest_version(manifest):
    if manifest["format_version"] != 1 or manifest["versions"] != _artifact_versions():
        raise ValueError("Artifact version mismatch; recreate using the current environment.")


def _read_strategies(specifications, directory):
    return {
        name: _read_strategy(specification, directory)
        for name, specification in specifications.items()
    }


def _read_strategy(specification, directory):
    """Verify location and checksum before unpickling a trusted local strategy."""
    filename = specification["filename"]
    if Path(filename).name != filename:
        raise ValueError("Strategy artifacts must reside in the supplied directory.")

    payload = (directory / filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != specification["sha256"]:
        raise ValueError("Strategy artifact checksum mismatch.")

    return pickle.loads(payload)
