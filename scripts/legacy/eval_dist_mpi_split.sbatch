#!/usr/bin/env bash
# edu02's reservation keeps two of its four L40S until 2026-12-31, so a
# 4+4 allocation cannot be scheduled. This is the closest run: four A30s
# on edu01 and the two free L40S on edu02.
#SBATCH --job-name=dist-mpi2
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --nodelist=edu01
#SBATCH --time=00:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-mpi-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-mpi-%j.err
#SBATCH hetjob
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --nodelist=edu02
#SBATCH --time=00:30:00

export VARIANT=split
exec bash /home/elia.gatti/dist-patoh/test/scripts/eval_dist_mpi.sbatch
