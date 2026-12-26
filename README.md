# heartcodec.cpp

Shared native HeartCodec primitives for future MuLaCover and SpanSynth consumers
in the gary4local / gary4juce ecosystem. Implementation follows sa3.cpp and uses
the shared [betweentwomidnights/ggml](https://github.com/betweentwomidnights/ggml) fork.

Clone with `git clone --recurse-submodules https://github.com/betweentwomidnights/heartcodec.cpp.git`.
The generator lives in [mulacover.cpp](https://github.com/betweentwomidnights/mulacover.cpp).
Only source, tooling and compact reports are published; weights, audio and raw
fixtures are excluded. See [third-party source/model terms](THIRD_PARTY_NOTICES.md).

**Native RVQ tokens now decode to 48 kHz stereo on the 8GB RTX 5070 Laptop.**
RVQ lookup, the full FP32 flow transformer, guided Euler sampling, stereo splitting,
window context, overlap/crossfade and trimming run locally using the shared GGML
fork. Flow and SQ weights load in separate stages. The laptop is the primary
native development workspace; Spark Docker containers generate upstream fixtures.
The coordinated GGML pin is now `fe905a4`, the shared fork on GGML v1.2.0
([GGML PR #26](https://github.com/betweentwomidnights/ggml/pull/26)). It includes the
CUDA F32-source fix from [GGML PR #21](https://github.com/betweentwomidnights/ggml/pull/21):
FP32 CUDA SQ and flow parity, which failed at the previous pin `b77ae79`, pass on it.
Earlier CUDA results below used `07b77b0`. See [shared-pin validation](docs/GGML_B77_ALIGNMENT.md)
for the `b77ae79` precision failure.
The [RVQ/flow and stereo report](docs/FLOW_AND_STEREO.md) records parity, memory,
and the small number of SQ rounding-boundary changes in the long fixture.

An opt-in [Torch CUDA Philox capability](docs/TORCH_CUDA_RNG.md) now supplies
bit-exact normal/exponential streams for MuLaCover sampling and codec noise.
The separate capability preserves frozen core/flow APIs and legacy seed behavior.
Matched RNG reproduces all 6,888 upstream F32 generator codes for the real-song
control; the full-song decoded waveform still fails its unchanged strict limits.

A separate [controlled-work capability](docs/CONTROLLED_WORK.md) supplies worker
progress and cooperative cancellation for encoding and staged stereo decoding.
The sibling MuLaCover raw-PCM job uses it without changing existing ABI tables.

An experimental [full waveform-to-RVQ encoder](docs/AUDIO_ENCODER.md) now runs
natively on the laptop through a separate negotiated C capability. CPU matches
all 9,840 CPU code IDs across five raw-audio fixtures. CUDA matches all 9,840
CUDA neural-stage oracle IDs; comparison against CPU still changes four codes
in one 50-second frame. See the [RVQ boundary investigation](docs/RVQ_BOUNDARY.md).
Strict intermediate activation gates
remain open on both backends. Encoder weights are F32; no encoder quantization
is implemented. Native encoding reproduces the guide for the accepted complete
MuLaCover continuation byte-for-byte, removing its audio-guide Python runtime.

Base SQ encode/quantize/decode continues to pass its frozen parity suite. MuLaCover
generator development lives in the sibling `mulacover.cpp` repository, where
FP32/BF16 prompt, symbolic, logits and KV-cache reference fixtures are established.

The [laptop development and quantization report](docs/LAPTOP_DEVELOPMENT.md) includes
local FP16, Q8, Q6, Q5_K_M, and Q4_K_M measurements. Q4_K_M reduces the combined SQ
weights from 641 MiB to 123 MiB, but changes encoder levels and reconstructed audio.
FP32 remains the SQ default; quantized SQ models are experimental.

Start native local work with:

```powershell
.\scripts\build-windows.ps1 cpu
.\scripts\build-windows.ps1 cuda
.\scripts\evaluate-windows.ps1 -Backend cuda -Suite parity
.\scripts\evaluate-windows.ps1 -Backend cuda -Suite quantization
.\scripts\evaluate-windows.ps1 -Backend cuda -Suite flow
.\scripts\evaluate-windows.ps1 -Backend cuda -Suite stereo
```

The frozen GGUF and fixture files are already present in this workspace and remain
outside Git. The [Docker workflow](docs/SPARK_WORKFLOW.md) remains available for
reference generation on Spark. Spark work continues to run inside Docker.
Native inference needs neither Python nor Torch. Optional checkpoint inspection,
conversion and offline comparison use the development Python requirements.

Reproduce the checkpoint inventory without installing PyTorch or downloading weights:

```powershell
python tools/inspect-heartcodec.py --output docs/checkpoint-audit.json
python -m unittest discover -s tests -v
```

The inspector reads HF metadata and bounded safetensors header ranges. It resolves
each model to an immutable revision and checks shard names, tensor names, and byte
counts against the index when present. Storage scenarios exclude execution memory.
The checked-in [audit](docs/checkpoint-audit.json) records exact checkpoint revisions.

The [implementation brief](shared-heartcodec-cpp-implementation-brief.md) defines the
larger roadmap. Sibling MuLaCover now has full-song matched-RNG F32 token parity
and experimental Q4_K_M generation; strict decoder waveform differences remain.
Encoder parity work remains open as recorded above; native custom-style prompt
preparation remains a separate MuLaCover milestone.
Quantization stays controlled per component; the flow GGUF currently requires F32.

Downstream builds consume `heartcodec::heartcodec` through `find_package` or
`add_subdirectory`, reusing an existing GGML target. The negotiated C ABI is
resolved through `heartcodec_get_api(HEARTCODEC_ABI_VERSION_1)`. See the
[integration contract](docs/C_ABI_V1.md) for ownership, layouts and build examples.

Keep 25 Hz / 128-channel SQ latents and 12.5 Hz / eight-stream RVQ tokens as distinct
representations. Generic missing operators belong in the shared GGML fork.
