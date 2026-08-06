#!/bin/bash
#SBATCH --nodes=1          # node count
#SBATCH --ntasks=1         # total number of tasks across all nodes
#SBATCH --cpus-per-task=2 # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --gres=gpu:1
#SBATCH --mem 4GB
#SBATCH -t 2:00:00

echo '    started at:' `date`

module purge
conda activate torchmd-net

mkdir -p logs

python train.py --conf ET-gpu.yaml --log-dir logs > train.log

echo '    finished at:' `date`
