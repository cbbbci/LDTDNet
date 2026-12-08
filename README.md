# LDTDNet

### LDTDNet: Lightweight Directional Temporal Dynamics Network for Motor Imagery EEG Decoding
##### Core idea: rhythmic temporal-spatial encoding + directional temporal coupling + directional temporal dynamics aggregation

## Abstract

LDTDNet is a compact neural network for motor imagery EEG decoding. It is designed to learn discriminative temporal-spatial representations while preserving interpretable temporal dynamics in motor imagery EEG signals.

- We propose a lightweight MI EEG decoding framework that integrates rhythmic temporal-spatial encoding, directional temporal coupling, and temporal dynamics aggregation.
- The RTSE module captures multi-scale rhythmic temporal-spatial patterns from EEG signals using parallel temporal convolutions and spatial filtering.
- The DTCM module models temporal dependencies in latent EEG representations, improving the ability to distinguish motor imagery classes.
- The DTTA module aggregates directional temporal dynamics for discriminative classification.
- Visualization scripts are provided to analyze representation evolution, class activation topography, Grad-CAM responses, and the alignment between raw mu/beta-band dynamics and DTTA responses.

## Requirements

- Python 3.11
- PyTorch 2.22

## Datasets

Please use consistent train/validation/test splits when comparing with other methods.

- BCI Competition IV-2a / BNCI2014-001
- BCI Competition IV-2b / BNCI2014-004
- HGD four-class motor imagery dataset
