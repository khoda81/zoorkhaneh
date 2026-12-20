"""One strict NPZ envelope for typed metadata and named JAX pytrees."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import ClassVar
from zipfile import BadZipFile

import jax
import numpy as np
from pydantic import BaseModel, ConfigDict


class Metadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    format: ClassVar[str] = "zoorkhaneh/2"


def write(file, metadata: Metadata, **groups):
    arrays = {}
    trees = {}
    for name, group in groups.items():
        leaves, tree = jax.tree.flatten(group)
        trees[name] = str(tree)
        for i, leaf in enumerate(leaves):
            arrays[f"{name}.{i}"] = np.asarray(leaf)
    header = metadata.model_dump(mode="json") | {"format": metadata.format, "trees": trees}
    np.savez(
        file, metadata=json.dumps(header, allow_nan=False), allow_pickle=False, **arrays
    )


def save(path, metadata: Metadata, **groups):
    """Replace the destination only after a complete archive has closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as file:
        write(file, metadata, **groups)
        file.close()
        os.replace(file.name, path)


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate archive metadata key")
    return result


def read(path, schema, templates, device):
    """Derive layout from trusted local code. Never reconstruct classes from file data."""
    try:
        archive = np.load(path, allow_pickle=False)
        if not hasattr(archive, "files"):
            raise ValueError("expected an NPZ archive")
        with archive:
            if "metadata" not in archive:
                raise ValueError("missing archive metadata")
            raw = archive["metadata"]
            if raw.shape or raw.dtype.kind != "U":
                raise ValueError("expected a scalar JSON header")
            header = json.loads(raw.item(), object_pairs_hook=_unique)
            if not isinstance(header, dict) or header.pop("format", None) != schema.format:
                raise ValueError(f"unsupported archive format, expected {schema.format}")
            trees = header.pop("trees", None)
            metadata = schema.model_validate_json(json.dumps(header, allow_nan=False))
            if metadata.model_dump(mode="json") != header:
                raise ValueError("incomplete or noncanonical archive metadata")
            layout = {
                name: jax.tree.flatten(group)
                for name, group in templates(metadata).items()
            }
            if trees != {name: str(tree) for name, (_, tree) in layout.items()}:
                raise ValueError("archive pytree structure mismatch")
            expected = {"metadata"}
            for name, (leaves, _) in layout.items():
                expected.update(f"{name}.{i}" for i in range(len(leaves)))
            if len(archive.files) != len(expected) or set(archive.files) != expected:
                raise ValueError("unexpected, missing or duplicate archive arrays")

            def restore(key, template):
                value = archive[key]
                if value.shape != template.shape or value.dtype != template.dtype:
                    raise ValueError(f"archive array mismatch: {key}")
                return jax.device_put(value, device)

            return metadata, {
                name: tree.unflatten(
                    [restore(f"{name}.{i}", leaf) for i, leaf in enumerate(leaves)]
                )
                for name, (leaves, tree) in layout.items()
            }
    except (BadZipFile, EOFError) as exc:
        raise ValueError("invalid or incomplete NPZ archive") from exc
