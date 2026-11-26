# Agent Instructions

## Tooling

- Prefer `fd` over `find` for locating files and directories when `fd` is available.
- Prefer `rg` (ripgrep) over `grep` for searching file contents when `rg` is available.
- If either tool is not installed, fall back to `find` / `grep`.

## Cluster

- The login node only submits. Do not compile a heavy target or run `mpirun` there.
- Submit with `sbatch` on account `vella.edu`. `edu-medium` is 2 hours. `edu-long` is 1 day. Keep one job in the queue.
- CPU work requests `--gres=gpu:0` and `--cpus-per-task=8`. Without a GPU the node allows 8 CPUs. With a GPU it allows 12 CPUs per GPU.
- Open MPI 4.1.5 has no SLURM PMI. Inside the allocation, launch with `mpirun --oversubscribe --bind-to none`. Do not use `srun`. Do not ssh or rsh onto a node outside the allocation.
- The job loads `CUDA/12.5.0`, puts OpenMPI 4.1.5 and GCCcore 13.3.0 on `PATH`, and sets `OMP_NUM_THREADS=1`, `NCCL_IB_DISABLE=1`, and `NCCL_NET_GDR_DISABLE=1`.
- Build into `logs/build-$SLURM_JOB_ID` (or `build/`). Do not write into `build-scale-cuda`.
- `sbatch --export` splits on commas, so a list goes through as `heavy+fallback0+cap`. Unset `ASAN_OPTIONS` before `--export=ALL`.
- Do not pipe `run_mpi`. Its failure flag is the return code.
- `sbatch` and `squeue` have to run outside the sandbox. The sandbox cannot see the Slurm controller.
