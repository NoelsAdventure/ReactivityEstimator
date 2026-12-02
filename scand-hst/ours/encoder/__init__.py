"""Hybrid encoder ("Ours"), TensorFlow 2.21 + tf-keras; run under `source stage2/env.sh`.

  backbone.py  HST human backbone (pinned human-scene-transformer f60bc7f) cut before mode induction, with measured-time step embedding
  model.py     robot context cross-attention, Gaussian mu/logvar readouts, STARS-equivalent decoder and loss (HybridVAE)
  data.py      numpy store -> TF batches (positions scaled by one train-only scalar; optional skeleton / head / cue inputs)
"""
