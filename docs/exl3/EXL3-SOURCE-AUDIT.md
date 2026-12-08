# EXL3 source and attribution audit

Audit date: 2026-12-06. This is a source and license inventory, not a legal opinion or a patent clearance. The conclusions apply to the checked-out revisions and specific paths below. No source code was copied into the port in this stage.

## Licenses and attribution

| Project | Revision | Relevant notices | Action when incorporating material |
| --- | --- | --- | --- |
| [exllamav3](https://github.com/turboderp-org/exllamav3/tree/1a572759cac402190a9a2b4e0d2cd0bed08c0896) | `1a572759cac402190a9a2b4e0d2cd0bed08c0896` | Root [MIT license](https://github.com/turboderp-org/exllamav3/blob/1a572759cac402190a9a2b4e0d2cd0bed08c0896/LICENSE), copyright 2025 Turboderp. | Preserve the copyright and permission notice with copies or substantial portions, including distribution materials as appropriate. Identify exact source files and modifications. |
| [llamAmpere](https://github.com/JakeATX/llamAmpere/tree/6ab8ccb8a4a746e5983abd5507e8919771c422bc) | `6ab8ccb8a4a746e5983abd5507e8919771c422bc` | Root [MIT license](https://github.com/JakeATX/llamAmpere/blob/6ab8ccb8a4a746e5983abd5507e8919771c422bc/LICENSE), copyright 2023-2026 The ggml authors. EXL3 files credit Turboderp and refer to `licenses/LICENSE-exllamav3`. | Retain the ggml MIT notice, Turboderp MIT notice and relevant file headers. Record the source revision, copied files and changes. |

The exllamav3 repository also has separate MIT licenses under `exllamav3/vendor/fla` (Songlin Yang, Yu Zhang, Zhiyuan Li) and `exllamav3/exllamav3_ext/rocm/vendor/rocm_wmma_gemm` (Adel Johar). Those apply if those components are incorporated, not automatically to all codec files. llamAmpere contains additional separately licensed vendor material. Inventory any actual transitive files and dependencies before redistribution; root-license identification is not a whole-distribution clearance. Its EXL3 documentation describes an independent reimplementation with exllamav3 as a reference, not a clean-room implementation. QTIP is also credited there; algorithm citations do not substitute for notices applicable to copied code. Model weights and datasets have their own terms. No patent review was performed.

## Strata quantization and relation to EXL3

Strata revision `209be8e612f987e3f1ccb76f74e2dd16368106eb`. The earlier index's EXL3-name search was too narrow: Strata has substantial trellis code under other names.

1. `terminal/tools/trellis/tqenc.hpp` and `tqenc.cpp` implement a tail-biting Viterbi encoder for Agention TQ2_T, TQK6, TQK7 and experimental TQK4/5 variants. `terminal/tools/trellis/blockldl.py` describes block Hessian feedback for those formats. These are useful algorithm references for trellis search and quantization research; they are not a demonstrated EXL3 encoder.
2. `engine/third_party/ggml/ggml-common-tq.h` defines TQ2_T/TQK6/TQK7 blocks: 128 weights, an FP16 scale, a 15-bit state and a format-specific stream and Hyb codebook. The separate experimental computed codebook is in `engine/src/kernels/cpu/tq_computed.hpp`. Its input geometry and codebooks cannot be assumed identical to EXL3.
3. `engine/include/strata/artifact/gguf_reader.hpp` identifies those formats, `engine/src/kernels/cpu/native_expert.cpp` dispatches their CPU expert rows, and `engine/src/prefill/moe_fused_iq.cu` has fused GPU prefill paths for selected TQ pairs. This is a useful indexed-MoE and scheduling reference, but porting these formats does not by itself decode EXL3 MCG.
4. By contrast, `llamampere/docs/exl3.md` documents EXL3 in 16x16 tiles, `32 * bits` bytes per tile, with separate `suh` and `svh` vectors and Hadamard transforms. It supports `mul1` only; its CPU indexed path is experimental and requires a special export, and CUDA indexed EXL3 is unsupported. The Mia metadata declares `mcg`, so it is not executable through that documented path as-is.

Search scope: `rg -n -i -l 'exl3|exllamav3|exllama'` over the Strata working tree, excluding JSON, JSONL, lock, SVG, CSV, HTML, map and text files, returned one benchmark README. This name-based search cannot prove absence of unnamed support; inspection of the named encoder, tensor layouts and dispatch above gives the narrower conclusion. No EXL3 MCG decoder, compatible converter, or parity test was found in the inspected paths. Numerical equivalence of shared QTIP concepts has not been tested.

## Follow-up before code reuse

- Choose exact files and preserve their notices in the actual distribution; review vendored components and their licenses individually.
- Specify EXL3 MCG codebook, bitstream, scale vectors, transforms and expert layout from the exllamav3 source and real checkpoint headers. Do not reinterpret Strata TQ blocks as EXL3.
- Compare indexed CUDA scheduling and activation transforms structurally, then implement EXL3-specific decoding and verify against independent reference vectors. The Qwen4 port, Rust converter and calibration remain unimplemented.
