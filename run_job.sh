#!/bin/bash

#SBATCH --job-name=rf_dev
#SBATCH --partition=sleuths
#SBATCH --reservation=kaschube-shared
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH --time=8:00:00

#SBATCH --output=/home/kong/out_sbatch/sparsify/analysis/run%j.txt
#SBATCH --error=/home/kong/out_sbatch/sparsify/analysis/err_run%j.txt

cat /etc/hosts
python rf_epoch.py