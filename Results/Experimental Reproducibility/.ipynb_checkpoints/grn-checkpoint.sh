#!/bin/sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 30
#SBATCH --time 48:00:00
#SBATCH --mem 48GB
module load python/3.9.16s
source new_venv/bin/activate
python NormLap/preprocess_grn.py