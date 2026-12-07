"""depthdash: diagnostic dashboard for monocular depth models.

Modules
-------
constants  evaluation resolution, depth range, sequences, models, sensor conditions
data       loaders for the public raw TartanGround and CitrusFarm formats
models     the five depth models through their public packages and weights
sensors    simulated sparse depth sensors (random, LiDAR-like, ToF-like)
align      per-frame alignments (disparity affine / scale, depth median / Huber scale)
planes     RANSAC plane extraction from the ground-truth depth
metrics    per-frame metrics (AbsRel, delta1, depth bands, image regions, plane deviation)
q6         multi-view MapAnything windows (question 6)
report     Hungarian answer text generated from the result tables
dashboard  builds the static HTML dashboard from the data/ folder
"""

__version__ = "1.0.0"
