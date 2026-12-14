# Python environment for qsm-forward runs on Bunya

`qsmf`: the env for qsm-forward runs on UQ's Bunya cluster, at `/scratch/user/uqaste15/projects/qsm-forward/env`.
It is built with [uv](https://docs.astral.sh/uv/) from the hashed lock file `qsmf.lock.txt` (Python 3.12.3,
Linux x86_64). `qsmf.in` lists the pins: the packages of the earlier `$SCR/envs/qsmf` venv as frozen on
15 Dec 2026 (pip included), plus `pyyaml` (which `setup.py` needs). The env's Python lives inside it, in `env/python`.

qsm-forward itself is not in the lock. It is installed on top, with `--no-deps`, at a pinned commit
(the 15 Dec 2026 build used `main` at 40127f5).

## Rebuild

In a job, never on a login node. The 90-day scratch purge may delete the env; rebuild it from the lock.

```bash
SCR=/scratch/user/uqaste15; E=$SCR/projects/qsm-forward/env; REV=40127f59f0b54475454a2b2bd528fdf051b9bccf
UVV=0.13.9; UV=$SCR/cache/tools/uv-$UVV/uv
[ -x $UV ] || { mkdir -p $(dirname $UV) && curl -fsSL https://github.com/astral-sh/uv/releases/download/$UVV/uv-x86_64-unknown-linux-gnu.tar.gz | tar -xz --strip-components=1 -C $(dirname $UV); }
export UV_CACHE_DIR=$SCR/cache/uv UV_PYTHON_INSTALL_DIR=$E/python   # cache safe to delete; the Python stays with the env
rm -rf $E
$UV python install --no-bin 3.12.3
$UV venv --allow-existing --managed-python --python 3.12.3 $E
$UV pip sync --python $E/bin/python --require-hashes --only-binary :all: envs/qsmf.lock.txt
$UV pip install --python $E/bin/python --no-deps "qsm-forward @ git+https://github.com/astewartau/qsm-forward@$REV"
```

To change a pin: edit `qsmf.in`, then
`$UV pip compile --python-version 3.12 --python-platform x86_64-unknown-linux-gnu --generate-hashes --no-header --only-binary :all: envs/qsmf.in -o envs/qsmf.lock.txt`.
