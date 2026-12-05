# Where the engine's weight file comes from. The engine uses its own format, .oe (quantised matrices, folded rows),
# converted from the release's safetensors (convert.py) and hosted next to, not inside, the transformers repo -- in a
# -Metal-8bit repo, like the separate -MLX / -GGUF repos, so transformers users never download it.
#
# A weight file belongs to one model: the transformers repo it was converted from. The bridge passes the repo
# nenya.generate() or nenya.chat() was asked for; a repo that is not in the table below has no engine weights
# (LookupError), so the bridge never runs one model's weights in place of another's. Each file is pinned to the commit
# that holds it, so a later upload never changes what an installed version runs.

import os

# The Base model's weights (nenya-mac 1.0.0). The repos moved from the ArsalanZ account to contrastivelabs in 2026-12
# and the Hub redirects the former names. Since nenya-mac 1.0.2 each row pins the commit that added config.json (tag
# v1.0.2): the same weight file as before, plus the file the Hub counts downloads by (COUNT_FILE).
MODEL_REPO = "contrastivelabs/Nenya-2.5B-A0.5B-Base"                  # the transformers repo the file was converted from
WEIGHTS_REPO = "contrastivelabs/Nenya-2.5B-A0.5B-Base-Metal-8bit"     # the repo hosting the file
FORMER_MODEL_REPO = "ArsalanZ/Nenya-2.5B-A0.5B-Base"                  # the Base's name before the move (nenya 1.0.0)
WEIGHTS_FILE = "Nenya-2.5B-A0.5B.oe"     # the engine weight file's path in that repo
WEIGHTS_REVISION = "4ff2c3aab1b26de940253059257447558106cd22"   # tag v1.0.2 (v1.0.0, b98a48a4, holds the same file)
ENV_OVERRIDE = "NENYA_MAC_WEIGHTS"       # a local file path wins over the Hub (development, tests, converted fine-tunes)
# The Hub counts a model repo's downloads by requests to config.json (its default query file); requests to .oe files
# are not counted. default_weights() asks for it after the weight file, once per machine and pinned commit.
COUNT_FILE = "config.json"

# Every model with published engine weights: model repo -> (weights repo, file, pinned commit). The engine itself is
# the same for all of them (one architecture); a new set of weights is one new row.
WEIGHTS = {
    MODEL_REPO: (WEIGHTS_REPO, WEIGHTS_FILE, WEIGHTS_REVISION),
    FORMER_MODEL_REPO: (WEIGHTS_REPO, WEIGHTS_FILE, WEIGHTS_REVISION),
    # Nenya 1 (nenya-mac 1.0.1, pinned at 5f440834, tag v1.0.0); 1.0.2 pins the commit that added config.json (tag
    # v1.0.2), which holds the same file.
    "contrastivelabs/Nenya-1": ("contrastivelabs/Nenya-1-Metal-8bit", "Nenya-1.oe",
                                "50d54eeb14a8daa79c648e8fb825a9dd665db318"),
}


def weights_source(repo_id=None):
    """(repo, file, revision) of the engine weights converted from the model repo `repo_id` (None: MODEL_REPO, the
    Base). LookupError if none are published for it."""
    try:
        return WEIGHTS[MODEL_REPO if repo_id is None else repo_id]
    except KeyError:
        raise LookupError(
            f"no Metal engine weights are published for {repo_id!r} (only for {', '.join(sorted(WEIGHTS))}). "
            f"Convert them with `python -m nenya_mac.convert {repo_id} <file.oe>` and set "
            f"{ENV_OVERRIDE}=<file.oe>") from None


def default_weights(repo_id=None, revision=None):
    """Path of the engine weight file for the model repo `repo_id`: $NENYA_MAC_WEIGHTS if set (for any repo), else
    downloaded from the Hub on first use and cached (huggingface_hub's cache; ~3.5 GB)."""
    local = os.environ.get(ENV_OVERRIDE)
    if local:
        if not os.path.exists(local):
            raise FileNotFoundError(f"{ENV_OVERRIDE}={local} does not exist")
        return local
    repo, name, pinned = weights_source(repo_id)
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, name, revision=revision or pinned)
    _count_download(repo, revision or pinned)
    return path


def _count_download(repo, revision):
    """Ask for the repo's config.json, the file the Hub counts downloads by. At a pinned commit a cached file needs no
    request, so this counts a machine's first download, not every start. It never fails the caller: offline, or a
    commit without the file, simply counts nothing."""
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, COUNT_FILE, revision=revision)
    except Exception:  # noqa: BLE001
        pass
