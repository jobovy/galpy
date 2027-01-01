"""Orbit integration on NVIDIA GPUs with galpy's own C code.

galpy's C potentials are compiled at run time for the GPU, unchanged, with
NVIDIA's runtime compiler NVRTC (``source.py`` puts the source together,
``nvrtc.py`` compiles it, ``driver.py`` runs it).
"""
