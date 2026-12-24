#!/bin/bash
# usage: run_all.sh <outdir> <variant:rings>...   two at a time
out=$1; shift
printf '%s\n' "$@" | xargs -P 2 -I{} bash -c 'v={}; HWLOC_COMPONENTS=-gl OMP_NUM_THREADS=2 HEAVY_MAX=4G heavy timeout -s KILL 300 mpirun -n 2 ../../.venv/bin/python mpi_diffusion_exchange.py ${v%:*} ${v#*:} > '"$out"'/$v.log 2>&1'
grep -hE "^RESULT|Error" "$out"/*.log | sort
