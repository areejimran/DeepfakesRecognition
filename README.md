# ArcFace Embeddings for Deepfake Detection

This repository trains ArcFace face-recognition models with two backbones
(ResNet-50 and Xception) and uses their identity embeddings to analyze real
versus fake videos from Celeb-DF and HiDF. Because ArcFace embeddings encode
identity, distances between them can signal whether a video is authentic.

## Overview

1. **Training:** ResNet-50 and Xception backbones are trained with ArcFace
   loss on WebFace42M. Loss, data, and training schedule are identical, so
   only the backbone differs. Accuracy is evaluated on CPLFW (10-fold).
2. **Embedding extraction:** a 512-d embedding is computed for every
   face-crop frame of each Celeb-DF and HiDF video (data the models never
   saw during training).
3. **Distance analysis:**
   - Intra-video consistency: distances between frames of the same real
     video versus the same fake video (up to 3 random pairs per video,
     seed 42).
   - Real-to-fake distance: how far a fake video lies from its paired real
     video.
   - Classification: whether a classifier can separate real from fake using
     these embeddings.

## Models

| Metric | ResNet-50 | Xception |
|---|---|---|
| Backbone | InsightFace ResNet-50 | timm legacy_xception |
| Parameters | 43M | 34.7M |
| Input to embedding | 112x112 face to 512-d | 112x112 face to 512-d |
| CPLFW accuracy | 94.24 ± 3.86 | 94.40 ± 3.93 |

## Datasets

| Dataset | Use | Contents |
|---|---|---|
| WebFace42M (200K subset) | Training | 200,000 identities, 4,161,025 images, random sample (seed 2048) |
| Celeb-DF | Embedding extraction | 6,529 videos (890 real, 5,639 fake) |
| HiDF | Embedding extraction | 8,722 videos (4,361 real, 4,361 fake) |

## Repository structure

- `training/`: ArcFace training scripts
- `embeddings/`: embedding extraction for Celeb-DF and HiDF
- `analysis/`: distance and classification analysis
