---
license: apple-amlr
pipeline_tag: image-to-3d
---

# FLiTo: Fast High-Fidelity 3D Generation via Image Supervision

FLiTo is a fast one-step image-to-3D model: it takes 0.2 s on B200 and 3.2 s on a MacBook with M5 Max. FLiTo generates the latent tokens of LiTo's tokenizer, which decodes them into 3D Gaussians with view-dependent appearance, and into meshes.
