# Running studies on a remote GPU server

The GUI can run on a laptop without a GPU while studies run on a server reached over SSH.

## Server

Automatic: define the host on the laptop (*Settings ▸ Execution hosts*, see below) and press *Set up host …*
(`iacstudio setup-host <host> [--with-tf]`); `scripts/setup_host.sh` then runs on the server with the plan shown first.
Manual:

```bash
python -m venv ~/venvs/iacstudio && source ~/venvs/iacstudio/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick the CUDA build of your server
pip install -e "/path/to/iac-studio[smp,nnunetv2]"
iacstudio doctor
```

Datasets, nnU-Net model folders and weight files must be on the server; the paths in the study configuration
refer to the server file system.

## Laptop

1. Make sure `ssh <host>` works without a password prompt (key + agent, or an entry in `~/.ssh/config`;
   jump hosts can be configured there or with *SSH options* `-J jumphost`).
2. *Settings ▸ Execution hosts ▸ Add SSH host*: host, interpreter (e.g. `~/venvs/iacstudio/bin/python` or
   `conda run -n iacstudio python`), work directory, optional environment (e.g. `CUDA_VISIBLE_DEVICES=1`).
3. *Test connection* shows the remote GPUs. Select the host in the toolbar.

## What happens

| action | remote command |
|---|---|
| Inspect / Estimate / Measure | `python -m iacstudio inspect|estimate [--probe] <uploaded config>` |
| Start study | upload `study.yaml` into `<workdir>/<run name>/`, then `nohup setsid python -m iacstudio run ...` |
| Monitor | `tail -F events.jsonl` over SSH (re-attach at any time with *Attach to run*) |
| Stop | creates `STOP`; the study stops at the next step, keeps checkpoints and can be resumed by starting it again |
| Kill | `kill -TERM` of the process group |
| Fetch results | `rsync` of the run directory without checkpoints and caches |

The study keeps running if the laptop is closed or the connection drops. Without the GUI the same can be done
with `ssh host 'iacstudio run study.yaml --output runs/x'`.
