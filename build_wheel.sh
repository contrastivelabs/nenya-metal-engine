#!/bin/bash
# Build the nenya-mac wheel on an Apple-silicon Mac (needs the Xcode command-line tools and `pip install build
# wheel`; users of the wheel need neither).
#   1. compile the engine (engine/) into nenya_mac/lib/: the host library and the kernel
#      source, which the engine compiles at load for the model's dimensions
#   2. build the wheel, retag it for macOS arm64 and check that it carries the library and the kernels
set -euo pipefail
cd "$(dirname "$0")"

LIB=nenya_mac/lib/libnenya_engine.dylib      # keep the names in step with nenya_mac/engine.py
KERNELS=nenya_mac/lib/kernels.metal

# --- 1. the engine library and kernels, from the pinned sources
# REUSE_LIB=1 skips the compile and packages the library and kernels already in nenya_mac/lib/: a release that changes
# only Python files (a new row in weights.py) then ships the last release's engine, byte for byte. The two files are
# checked against the wheel REUSE_WHEEL (default: the newest in dist/), so what is reused is what was published.
if [ "${REUSE_LIB:-0}" = 1 ]; then
    [ -f "$LIB" ] && [ -f "$KERNELS" ] || { echo "REUSE_LIB=1, but nenya_mac/lib/ holds no built engine" >&2; exit 1; }
    REF=${REUSE_WHEEL:-$(ls -t dist/*.whl 2> /dev/null | head -n 1)}
    [ -n "$REF" ] || { echo "REUSE_LIB=1 needs the earlier wheel to compare with (REUSE_WHEEL=...)" >&2; exit 1; }
    python - "$REF" "$LIB" "$KERNELS" <<'CHECK'
import hashlib, sys, zipfile
ref, files = sys.argv[1], sys.argv[2:]
z = zipfile.ZipFile(ref)
for f in files:
    here = hashlib.sha256(open(f, "rb").read()).hexdigest()
    there = hashlib.sha256(z.read(f)).hexdigest()
    if here != there:
        sys.exit(f"{f} is not the file in {ref} ({here[:12]} vs {there[:12]}): compile instead")
    print(f"{f}: the same bytes as in {ref} (sha256 {here[:16]})")
CHECK
else
    [ -f engine/engine.mm ] && [ -f engine/kernels.metal ] || { echo "engine/ lacks engine.mm or kernels.metal" >&2; exit 1; }
    mkdir -p nenya_mac/lib
    # CXX / SDKROOT: call a compiler directly instead of the /usr/bin/clang++ shim (which goes through xcrun), e.g.
    #   CXX=/Library/Developer/CommandLineTools/usr/bin/clang++ SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
    CXX="${CXX:-clang++}"
    "$CXX" ${SDKROOT:+-isysroot "$SDKROOT"} -O2 -std=c++17 -fobjc-arc -dynamiclib -arch arm64 -mmacosx-version-min=11.0 \
        -framework Metal -framework Foundation -o "$LIB" engine/engine.mm
    cp engine/kernels.metal "$KERNELS"
fi

# --- 2. wheel, tagged for Apple silicon (macOS 11+, arm64). Earlier build outputs are moved aside, never deleted
# (old_builds/<time>/): the earlier wheels stay at hand.
STAMP=$(date +%Y%m%d%H%M%S)
for d in build dist; do
    if [ -e "$d" ]; then mkdir -p "old_builds/$STAMP" && mv "$d" "old_builds/$STAMP/"; fi
done
if python -c "import build.__main__" 2> /dev/null; then
    python -m build --wheel
else        # without PyPA's build: pip builds the same wheel with the same backend
    python -m pip wheel . --no-deps -w dist
fi
python -m wheel tags --remove --python-tag py3 --abi-tag none --platform-tag macosx_11_0_arm64 dist/*.whl
WHEEL=$(ls dist/*.whl)
python - "$WHEEL" <<'EOF'
import sys, zipfile
names = zipfile.ZipFile(sys.argv[1]).namelist()
missing = [f for f in ("nenya_mac/lib/libnenya_engine.dylib", "nenya_mac/lib/kernels.metal") if f not in names]
if missing:
    sys.exit(f"the wheel lacks {missing}")
print(f"{sys.argv[1]}: {len(names)} files, engine library and kernels included")
EOF
ls -la dist/
