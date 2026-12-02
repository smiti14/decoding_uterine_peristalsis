#!/bin/bash -l
#
#SBATCH --job-name=cine_unetlstm
#SBATCH --nodes=1 
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4                 # Number of CPU cores per task
#SBATCH --gres=gpu:rtx2080ti:1            # Request 1 GPU (gpu type)
#SBATCH --time=24:00:00 

module load python

source #venv path

cd #scripts directoru path

python main.py