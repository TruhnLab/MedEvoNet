# OpenEvolve (MedEvoNet fork)

Vendored copy of [codelion/openevolve](https://github.com/codelion/openevolve)
(v0.2.23, Apache-2.0) with local patches required by MedEvoNet. The patched files
relative to the upstream wheel are:

- `openevolve/controller.py`
- `openevolve/database.py`
- `openevolve/process_parallel.py`

All other files are unmodified and reproduced here only so that MedEvoNet has a
self-contained working tree.

Installed as an editable dependency by the top-level `MedEvoNet/pyproject.toml`.
