"""SwiG nested sampling for LISA massive black hole binaries."""

import jax

# Everything downstream (gw_response, Fisher comparisons, likelihoods) assumes
# float64; must run before any jax array is created.
jax.config.update("jax_enable_x64", True)

# jacfwd-differentiated waveform+response graphs take minutes to compile; cache them.
jax.config.update("jax_compilation_cache_dir", __import__("os").path.expanduser("~/.cache/jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)

__version__ = "0.0.1"
