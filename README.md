# World Models for CarRacing

This repository contains the project developed for the Deep Learning exam.  
The goal of the project is to study and implement a World Models architecture for the `CarRacing` environment, using PyTorch.

The project is inspired by the World Models framework, where an agent learns a compact latent representation of the environment and uses it to train a controller. The architecture is composed of three main parts:

1. **Vision model (VAE)**  
   A convolutional Variational Autoencoder is trained to encode raw RGB frames from the CarRacing environment into a low-dimensional latent vector.

2. **Dynamics model (MDN-RNN / Transformer-M)**  
   A temporal model is trained to predict the evolution of latent states conditioned on the agent actions.  
   Two alternatives are considered:
   - an MDN-RNN based on an LSTM and a Mixture Density output;
   - a Transformer-based dynamics model.

3. **Controller**  
   A linear controller maps the latent representation, and optionally the memory state of the dynamics model, to continuous actions: steering, gas and brake.  
   The controller is trained with CMA-ES, an evolutionary optimization algorithm.


## Repository structure

```text
carracing/
├── VAE/              # Variational Autoencoder model and training script
├── MDNRNN/           # MDN-RNN dynamics model and training script
├── TRASFORMER/       # Transformer-based dynamics model
├── CONTROLLER/       # CMA-ES controller training and rollout code
├── UtilityVAE/       # Utilities for VAE visualization and decoding
├── UtilityRNN/       # Utilities for MDN-RNN evaluation and rollout
├── UtilityTRS/       # Utilities for Transformer evaluation and rollout
├── notebooks/        # Experiments and analysis notebooks
├── dataset.py        # Dataset utilities for CarRacing episodes
├── encode_dataset.py # Script to encode raw episodes into latent trajectories
└── latent_dataset.py # Dataset utilities for latent sequence training