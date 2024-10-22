#!/bin/bash

#SBATCH --job-name=dae
#SBATCH --partition=sleuths
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1:00:00

#SBATCH --output=/home/kong/out_sbatch/sparsify/DAE/run%j.txt
#SBATCH --error=/home/kong/out_sbatch/sparsify/DAE/err%j.txt

# Define the list of integers
dae_ls="4 6 10 16 20 24 28 32"
echo "List of DAE sizes: $dae_ls"
job_id=$SLURM_JOB_ID

# Run the Python script and pass the list
python3 train_dev_ae.py --dae_sizes $dae_ls --job_id $job_id