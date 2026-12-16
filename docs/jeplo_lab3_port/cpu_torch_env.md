# CPU torch venv for the JEPLO port (not committed; machine-local)

Created 2026-12-16 with `uv 0.13.6`:

```bash
uv venv --python 3.12 /home/kevin/Documents/Projects/cerberus-robotics/data/ref/venv_cpu
VP=/home/kevin/Documents/Projects/cerberus-robotics/data/ref/venv_cpu/bin/python
uv pip install --python $VP 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $VP tensordict 'rsl-rl-lib==5.5.1' onnx onnxruntime numpy pytest pyyaml scipy
uv pip install --python $VP --no-deps -e /home/kevin/Documents/Projects/cerberus-robotics/third_party/jeplo/training/lejepa
```

## Versions

- Python 3.12.16 (Clang 23.1.3 build)
- `torch==2.11.0+cpu` — exact version pinned by Lab 3.0 and present on the PyTorch CPU index (wheel 181.5 MiB); CUDA not available
- `tensordict==0.15.7`
- `rsl-rl-lib==5.5.1` (pulls `gitpython==3.2.1`, `tensorboard==2.22.0`)
- `onnx==1.23.2`, `onnxscript==0.7.2`, `onnxruntime==1.32.0`
- `numpy==2.5.5`, `pytest==9.2.0`, `pyyaml==6.0.5`, `scipy==1.18.1`
- `lejepa==0.0.1` (editable from `third_party/jeplo/training/lejepa`, `--no-deps`; `scipy` installed separately because lejepa imports it)

## Sizes / checks

- Venv total: **1.1 GB** (`du -sh .../data/ref/venv_cpu`) — under the ~1.5 GB budget.
- Imports checked in venv: `import lejepa` OK; `torch.distributed.nn.ReduceOp` OK; `torch.distributed._functional_collectives.all_reduce` OK (no torch-2.11 private-API failure).
