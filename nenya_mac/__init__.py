# nenya_mac: the Metal engine for the Nenya models on Apple silicon, as a pip package (nenya-mac). build_wheel.sh
# compiles the engine sources in engine/ into nenya_mac/lib/; the engine weight file is converted from a model's
# release (convert.py) and hosted on the Hub (weights.py).
#
# The pip package `nenya` talks to this module through the contract below (its nenya/mac.py); keep it stable, or bump
# ENGINE_API_VERSION in both places.
#
#   ENGINE_API_VERSION                      3  (2 added top_k to Engine.generate, 3 top_p and min_p)
#   available() -> bool                     the engine library loads and a Metal device exists
#   default_weights(repo_id=None) -> str    path of the engine weight file converted from the model repo `repo_id`
#                                           (None: the release's), downloaded and cached on first use; LookupError
#                                           when no engine weights are published for that repo
#   Engine(weights, max_ctx=16384)          one decoding session: reset / append / logits / generate / pos
#                                           (generate's sampling: temperature, top_k, top_p, min_p, seed, stop)

from .engine import Engine, available, library_path
from .weights import (MODEL_REPO, WEIGHTS, WEIGHTS_FILE, WEIGHTS_REPO, WEIGHTS_REVISION, default_weights,
                      weights_source)

ENGINE_API_VERSION = 3
# 1.0 = the Nenya 1 generation: 1.0.0 shipped the Base model's weights, 1.0.1 adds Nenya 1's (the engine is unchanged).
# The first two numbers follow the newest weights the package knows, the third counts its own releases.
__version__ = "1.0.2"

__all__ = ["ENGINE_API_VERSION", "Engine", "MODEL_REPO", "WEIGHTS", "WEIGHTS_FILE", "WEIGHTS_REPO",
           "WEIGHTS_REVISION", "available", "default_weights", "library_path", "weights_source"]
