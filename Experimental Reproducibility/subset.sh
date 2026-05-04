#!/bin/sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 1
#SBATCH --time 24:00:00
#SBATCH --mem 200GB
module load python/3.9.16s
source new_venv/bin/activate
python NormLap/subsetting.py