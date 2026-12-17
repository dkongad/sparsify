# Sparsify — Developing Autoencoders & Representation Learning Explorations

Exploring the functional advantages of progressive capacity expansion, sparsification, and decorrelation in unsupervised or self-supervised learning.

## Related Paper and Codebase

This repository contains the concept development and early prototypes for the **Developing Autoencoder (Dev-AE)** project published in:

> **Developing Autoencoder: Incremental Bottleneck Expansion Leads to an Informed Latent Space**  
> Deyue Kong<sup>\*</sup>, Jonas Elpelt<sup>\*</sup>, David Vogenauer<sup>\*</sup>, Markos Genios, and Matthias Kaschube (<sup>\*</sup>equal contribution)  
> *Proceedings of the First Workshop on NeuroAI Multimodal Intelligence @ AAAI 2026*, PMLR 308:58–66, 2026  
> [[PMLR Paper]](https://proceedings.mlr.press/v308/kong26a.html) · [[PDF]](https://raw.githubusercontent.com/mlresearch/v308/main/assets/kong26a/kong26a.pdf)

As the project matured toward publication, the Developing Autoencoder experiments were developed further and refactored into a dedicated repository by David Vogenauer:

- **Paper reproduction codebase:** [`davidvgr/developing-autoencoders`](https://github.com/davidvgr/developing-autoencoders)

If you are looking specifically to reproduce the benchmarks and figures in the published paper, please refer to [`davidvgr/developing-autoencoders`](https://github.com/davidvgr/developing-autoencoders). This repository contains earlier developmental prototypes together with several broader exploratory directions—such as continuous-time recurrent autoencoders, Variational Autoencoders, and Denoising Autoencoders.

---

## What's in This Repo

### 1. Developing Autoencoder (Dev-AE) Prototypes
- **Bottleneck expansion** (`src/solver.py`): Prototypes comparing static autoencoders against developing autoencoders whose bottleneck grows over training epochs, including different growth strategies: random initialization (`naiv`) and weight-duplication / "cell-division" (`cell_division`) expansion schemes.

- **Receptive field & spatial-frequency analysis** (`src/receptive_field.py`, `analysis/get_rf.py`, `analysis/rf_freq.py`, `analysis/rf_epoch.py`, `notebooks/developing_ae/rf_test.ipynb`): Linear receptive field estimation, activation maximization across training epochs, and radially averaged spatial-frequency power spectra comparing static vs. developing autoencoders.
- **Latent space decoding & visualizations** (`analysis/rep_decode.py`, `notebooks/developing_ae/decoding.ipynb`, `notebooks/developing_ae/plot4Bernstein.ipynb`): Downstream classification/decoding comparisons (SVM, logistic regression, MLP) and Bernstein 2024 summary figures.

### 2. Additional Explorations (Beyond the Paper)
- **Continuous-Time RNN Autoencoders (CTRNN / RNN-AE)** (`src/rnns.py`, `src/solver_rnn.py`, `notebooks/rnn_ae/`): Exploring recurrent autoencoders trained on temporally repeated noisy MNIST sequences to study temporal dynamics, neuron-neuron correlations across training checkpoints, and latent space organization (`analysis/rnn_activations_corr.py`, `analysis/latent_representation.ipynb`).
- **Effective Dimensionality & Correlation Structure** (`src/dim.py`): Participation-ratio effective dimensionality (`calculate_dimension`) and hierarchical clustering of activation correlation matrices (`cluster_corr`).
- **Baselines, Sweeps & Contrastive Prototyping** (`notebooks/baselines/`, `experiments/`, `src/dataset.py`): Baseline MLP AE, Convolutional AE, and VAE implementations; Weights & Biases bottleneck-dimension and hyperparameter sweeps (`src/solver_wandb.py`); and pairwise contrastive MNIST dataset utilities.

---

## Repository Structure

```text
sparsify/
├── src/
│   ├── autoencoder.py            # MLP Autoencoder, ConvAutoencoder, and VAE models
│   ├── rnns.py                   # Continuous-time RNN (CTRNN) and RNNNet autoencoder
│   ├── solver.py                 # Training/evaluation loops & Dev-AE bottleneck expansion
│   ├── solver_rnn.py             # RNN-AE sequence generation, training, and activation helpers
│   ├── solver_wandb.py           # Weights & Biases sweep training and logging utilities
│   ├── dim.py                    # Effective dimensionality & correlation clustering
│   ├── receptive_field.py        # Linear receptive field estimation
│   └── dataset.py                # Pairwise contrastive MNIST dataset helper
├── experiments/
│   ├── static_and_dev.py         # Static vs. Developing AE comparison on CIFAR-10
│   ├── train_dev_ae.py           # CLI script comparing Static vs. Developing AE on MNIST
│   ├── sweep_ae_params.py        # W&B hyperparameter sweep for MNIST MLP AEs
│   ├── increase_dim.py           # W&B bottleneck-size sweep (MLP AE)
│   ├── increase_dim_vae.py       # W&B bottleneck-size sweep (VAE)
│   └── increase_dim_rnnae.py     # W&B bottleneck-size sweep (RNN-AE)
├── analysis/
│   ├── get_rf.py                 # Activation maximization & radial PSD RF comparison
│   ├── rf_freq.py                # Spatial-frequency power spectrum analysis of RFs
│   ├── rf_epoch.py               # Receptive field evolution across training epochs
│   ├── rep_decode.py             # Downstream decoding accuracy (Static vs. Dev-AE)
│   ├── rnn_activations_corr.py   # Cross-epoch RNN activation correlation plots
│   ├── latent_representation.py  # Latent representation extraction script
│   └── latent_representation.ipynb
├── notebooks/
│   ├── developing_ae/
│   │   ├── train_AE_dev.ipynb        # Static vs. Dev-AE on CIFAR-10
│   │   ├── train_AE_dev_mnist.ipynb  # Static vs. Dev-AE on MNIST
│   │   ├── rf_test.ipynb             # Linear RF & activation maximization analysis
│   │   ├── decoding.ipynb            # Latent representation decoding & UMAP/t-SNE
│   │   ├── plot4Bernstein.ipynb      # Bernstein 2024 summary figure plots
│   │   └── loss_compare.ipynb        # Training loss comparison plots
│   ├── rnn_ae/
│   │   ├── train_rnn_AE.ipynb            # CTRNN autoencoder training & diagnostics
│   │   └── train_rnn_AE_checkpoint.ipynb # Checkpoint dimensionality & correlation analysis
│   └── baselines/
│       ├── train_AE.ipynb        # Standard MLP autoencoder baseline
│       ├── train_convAE.ipynb    # Convolutional autoencoder baseline
│       └── train_VAE.ipynb       # Variational autoencoder baseline
└── requirements.txt
```

---

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run experiments from the repository root:**
   ```bash
   # Compare static vs. developing autoencoder on CIFAR-10
   python experiments/static_and_dev.py

   # Run a Weights & Biases bottleneck-size sweep (requires wandb login)
   python experiments/increase_dim.py
   ```

3. **Explore notebooks:**
   Launch Jupyter from the repository root (`jupyter lab` or `jupyter notebook`) and open any notebook under `notebooks/` or `analysis/`. Rendered outputs and plots from earlier runs are preserved in the notebooks for convenient browsing. Datasets (MNIST and CIFAR-10) download automatically into `./data/` via `torchvision`.

---


## Acknowledgement
The documentation and refactoring of this codebase is supported in part by complimentary access to Google Antigravity and Gemini 4 Neon to accelerate workflows. I thank the Antigravity team for their generosity.
