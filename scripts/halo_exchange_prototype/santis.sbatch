#!/bin/bash -l
#SBATCH --job-name=halo-exchange-proto
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --uenv=icon/26.7:v1
#SBATCH --view=default
#SBATCH --output=%x-%j.out
# CPU only. ROOT keeps the clones and the venv for later runs.
set -uo pipefail
ulimit -c 0
export MPICH_CC=gcc MPICH_CXX=g++
ROOT=${ROOT:-$SCRATCH/halo-exchange-proto}
CI=/capstor/store/cscs/userlab/cwci02/icon4py/ci/testdata
mkdir -p $ROOT/bin $ROOT/testdata
export PATH=$ROOT/bin:$PATH UV_LINK_MODE=copy UV_CACHE_DIR=$ROOT/uv-cache
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$ROOT/bin UV_NO_MODIFY_PATH=1 sh
for r in "gt4py halo-exchange-proto" "icon4py gt4py-halo-exchange-proto"; do
  set -- $r
  [ -d $ROOT/$1/.git ] || git clone -q --branch $2 https://github.com/havogt/$1.git $ROOT/$1 || exit 2
  git -C $ROOT/$1 fetch -q origin $2 && git -C $ROOT/$1 checkout -q --detach FETCH_HEAD || exit 2
  echo "COMMIT $1 $(git -C $ROOT/$1 log -1 --format='%h %s')"
done
cd $ROOT/icon4py
if [ ! -f $ROOT/venv.ok ]; then
  CC=gcc CXX=g++ GHEX_USE_GPU=OFF uv sync --frozen --no-binary-package mpi4py --no-binary-package pymetis \
    --extra distributed --extra testing --extra io --python "$(which python3)" > $ROOT/sync.log 2>&1 || { tail -30 $ROOT/sync.log; exit 3; }
  touch $ROOT/venv.ok
fi
uv pip install -q --python .venv/bin/python --no-deps -e $ROOT/gt4py || exit 4
PY=$PWD/.venv/bin/python
$PY -c "import gt4py, ghex, pymetis; print('gt4py', gt4py.__file__, 'ghex', ghex.__version__)" || exit 5
[ -e $ROOT/testdata/grids ] || ln -s $CI/grids $ROOT/testdata/grids
export ICON4PY_TEST_DATA_PATH=$ROOT/testdata ICON4PY_ENABLE_GRID_DOWNLOAD=0 ICON4PY_ENABLE_TESTDATA_DOWNLOAD=0 OMP_NUM_THREADS=4
OUT=$ROOT/out/$SLURM_JOB_ID; mkdir -p $OUT
cd scripts/halo_exchange_prototype
for n in 2 4 16; do
  for v in "three 0" "two 0" "one 0" "one 1" "none 0" "none 1" "none 2" "short 1"; do
    log="$OUT/$n-${v/ /-}.log"
    timeout 300 srun -n $n --cpu-bind=cores $PY mpi_diffusion_exchange.py $v > "$log" 2>&1
    echo "ranks=$n variant=$v exit=$? $(grep -a '^RESULT' "$log")"
  done
done
