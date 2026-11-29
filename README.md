# NoTensorLlama

> **Notice — this release is currently outdated for RDNA2 use.** For
> llama.cpp on Radeon RX 6000 (gfx1030) the better experience today is
> [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts)
> — measured on the reference box against this release (30.11.2026): LFM3‑1.7B
> decode **188.7 → 220.1 tok/s** (+17 %, serve), Qwen3.8‑Flash‑Next UD‑IQ1_S
> with CPU experts **17.4 → 31.1 tok/s** (+79 %) at 12.8 GiB through its VRAM
> expert cache (`--moe-cache-mib 8000`; its automatic cache, 15.1 GiB, adds
> +28 % prefill). Its terms: symmetric K/V cache types (`-ctk q8_0 -ctv q8_0`;
> the `-ctk q8_0 -ctv q4_0` mix is refused), and Inkling‑2‑Mini is not yet in its
> current base. This repository remains the reference baseline for those numbers
> and the home of the Inkling‑2 serving preset on llama.cpp.

The llama.cpp-based **prune fork**: llama.cpp mainline (ggml‑org master
`84250b88ee`, 2026‑11‑29) plus the fork's hw‑prune build pruning (backends and
CPU variants that never run on the target are OFF in the build), its
nextn/MTP draft‑context guards, and the server's **Inkling‑2 serving preset**
(`--inkling2-preset` / `-ink`). It keeps the expert bank of a fine‑grained MoE
(Qwen3.8‑Flash‑Next, 512 routed experts/layer) in system RAM and pulls only the
routed experts of each token — the line of work that made a 177B‑class hybrid
runnable on one consumer AMD card before the specialized engine existed, and its
permanent A/B baseline.

Measured on the reference box (RX 6800 16 GB + Ryzen 7 5800X3D + 64 GB DDR4,
PCIe 3.0, Arch Linux, ROCm 7.2) at this release's gate:

| model | posture | decode | prefill | VRAM |
|---|---|---|---|---|
| LFM3‑1.7B QAD‑Q4_0 | all on GPU, the launcher's default flags | **191.3 tok/s** | 6,181 tok/s | 2.3 GiB |
| Qwen3.8‑Flash‑Next UD‑IQ1_S (Swift 1.5) | `-ngl 99 -ncmoe 99`, all experts in RAM, q8_0 K/V, 8K ctx | **16.5–17.3 tok/s** | 182 tok/s | 5.4 GiB |
| Inkling‑2‑Mini UD‑Q2_K_XL | `--inkling2-preset` (loop‑core experts on GPU, the rest in RAM), 32K ctx | **30.3 tok/s** | 75 tok/s | 6.5 GiB |
| Inkling‑2‑Mini UD‑Q2_K_XL | plain, all on GPU, 32K ctx | 40.5 tok/s | 750 tok/s | 10.2 GiB |

Against the fork before the mainline climb: LFM3 +4 % decode, Qwen3.8‑Flash‑Next
+5…10 % decode, Inkling‑2‑Mini through the preset +39 % decode / +17 % prefill.
MTP drafting on the UD‑IQ1_S shards does not work in llama.cpp — the shards carry
no MTP/nextn layers ("model doesn't contain MTP layers"); use the specialized
engine for that. Source: fork `hwprune-ud31` @ `6345b75962`; llama.cpp lineage,
MIT license — see `LICENSE` and [PROVENANCE-PRIVACY.md](PROVENANCE-PRIVACY.md).

---

## Quickstart

**0. Requirements** — same reference box as the companion engine NoTensorStrata
(Arch Linux, ROCm/HIP gfx1030, 64 GB RAM); this fork is the conservative
baseline.

**One-command start** — [`bin/notllama`](bin/notllama):

```bash
notllama select /path/to/models   # once: the models root
notllama doctor                   # present / missing / what to run next
notllama build                    # the verified build
notllama                          # llama-server at the validated flags
notllama version                  # print the built version
```

Extra server flags via `LLAMA_EXTRA` (the Inkling‑2 preset: `LLAMA_EXTRA=--inkling2-preset`).
The models root is remembered in `~/.notensor/models-dir` (shared with
NoTensorStrata's launcher).

**1. Build** (HIP, gfx1030):

```bash
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --config Release -j$(nproc)
```

**2. Models — the validated postures**

```bash
# LFM3-1.7B (fits the card): the launcher's default flags
./build-hip/bin/llama-server -m ${NOTENSOR_MODELS}/LFM3-1.7B-QAD-Q4_0.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -c 100000 --jinja --cache-ram 0

# Qwen3.8-Flash-Next UD 3.1 IQ1_S (3 shards, ≈ 92 GB): every expert in RAM, measured posture
./build-hip/bin/llama-server -m ${NOTENSOR_MODELS}/UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 --jinja --cache-ram 0

# Inkling-2-Mini (UD-Q2_K_XL): the fork's serving preset - loop-core experts on the GPU,
# the rest in RAM, ubatch 16, q8_0 K/V
./build-hip/bin/llama-server -m ${NOTENSOR_MODELS}/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf \
  -ngl 99 -fa on --inkling2-preset -c 32768 --jinja --cache-ram 0
```

`${NOTENSOR_MODELS}` is the shards directory — export it or replace the
placeholder (the placeholder comes from the import's path sanitization, see
[PROVENANCE-PRIVACY.md](PROVENANCE-PRIVACY.md)). The IQ3_XXS GSQ‑RCO quant
(ukisai's "Swift‑1.5" repo) was this fork's earlier validated model; it was not
re‑validated at this release.

## Role and status

This fork's remaining costs were in generic MoE dispatch, not knobs — the
campaign moved to the specialized engine (NoTensorStrata) after it sustained
29.2 tok/s on identical weights. This repository is kept as (a) the reference
baseline for that measurement, (b) the Inkling‑2 serving preset on llama.cpp,
and (c) the record of what generic‑dispatch offload costs. **The expert‑pool
knob work (`GGML_MOE_*`) is not in this tree**: it lives on the fork's sibling
branch `port-29887-moe-cache` and is superseded, on RDNA2, by the
rdna‑boosts line (the notice above). Feature development happens in
NoTensorStrata; this release is a snapshot, not a moving line.

## License

MIT, inherited from llama.cpp (see `LICENSE`). Upstream README and agent
notes preserved as `README-upstream.md` / `AGENTS-upstream.md`.
