# nenya_mac/lib

Where the compiled engine goes. These files are build outputs, not source, and are bundled into the macOS arm64
wheel:

| File | What |
|---|---|
| `libnenya_engine.dylib` | The engine host library (`engine/engine.mm` with its C API), built by `build_wheel.sh` |
| `kernels.metal` (or a `.metallib`) | The Metal kernels, compiled at load for the model's dimensions |

The names are set in `../engine.py` (`LIB_NAME`, `KERNELS_NAME`).
