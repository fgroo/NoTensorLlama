# Provenance and privacy

## Source

| | |
|---|---|
| Fork | llama.cpp-hwprune, branch `hwprune-ud31`, commit `6345b75962` (2026-11-29) |
| Imported | working tree, source only — `.git`, build trees, model shards (`*.gguf`/`*.bin`), logs excluded |
| History | intentionally not published (privacy): this release starts a fresh history; source is re-imported from the named commit whenever the fork moves (the substitutions below re-run per import). Hashes cited in the companion paper refer to the original branch. |
| License | MIT, inherited from llama.cpp (`LICENSE`). Upstream README/agent docs preserved as `README-upstream.md` / `AGENTS-upstream.md`. |

## Content changes made for this import (privacy sanitization)

The source tree carried **2,111 files with author-local absolute paths**
(the fork was developed in place). All of them were mechanically rewritten
with these exact substitutions, applied to file contents only:

| original prefix | replacement |
|---|---|
| `/run/media/admin/Volume/CachyOS-Archive/models` | `${NOTENSOR_MODELS}` |
| `/run/media/admin/Volume` | `${NOTENSOR_VOLUME}` |
| `/home/admin/hackathon-agent` | `${NOTENSOR_WORKSPACE}` |
| `/home/admin/notensor-dev/hwprune-logs` | `${NOTENSOR_LOGS}` |
| `/home/admin/bin` | `${HOME}/bin` |
| `/home/admin` | `${HOME}` |

Post-substitution scan: **0 files** contain the original local paths.
Set the `${NOTENSOR_*}` variables (or replace the placeholders) when
running scripts that referenced absolute locations.

## Re-import and fresh-history procedure (no human maintainer; agents rebuild this repo)

This repository is **rebuilt, not maintained forward**. An agent
following these steps reproduces it. No python is required — one bash
import tool plus git:

1. **Run the import tool** from the operator workspace
   (substitute the current fork commit and date):
   ```bash
   infrastructure/tools/notensor_llama_import.sh \
     notensor-dev/hwprune \
     notensor-release/NoTensorLlama <fork-sha> hwprune-ud31 <date>
   ```
   It copies the fork's git-tracked files only, preserves the
   release-authored files (`README.md`, `AGENTS.md`,
   `PROVENANCE-PRIVACY.md`, `AGENTS-upstream.md`,
   `README-upstream.md`), removes files the fork deleted, re-runs the
   substitution table above on changed text files, and fails on any
   author-local path leak.
2. **Verify before the reset**: fresh-clone build following the
   README's build command (must compile); `git grep` leak scan clean.
3. **Squash to a fresh single-commit history**:
   ```bash
   git checkout --orphan release-fresh
   git add -A
   git commit -m "NoTensorLlama: source-only release import of llama.cpp-hwprune @ <fork-sha> (hwprune-ud31, <date>)"
   git branch -M release-fresh main
   git reflog expire --expire=now --all
   git gc --prune=now --aggressive
   ```
4. **Verify the result**: exactly one commit by the publish identity;
   a fresh clone works; the tree diff against the pre-reset working
   tree is empty.

## What is NOT here

Model shards, the trained routing-predictor checkpoints, soak logs and
traces — none are part of this repository.

## Re-cut 20261129: the fork climbed onto ggml-org master

- Fork: `hwprune-ud31` @ `6345b75962` (2026-11-29) = ggml-org/llama.cpp master 84250b88ee (2026-11-29) merged with the fork's
  hw-prune build pruning, its nextn/MTP draft-context guards and the server's `--inkling2-preset`; the fork's
  working notes and gate tooling (docs/llama-climb/, tools/llama-climb/) are not part of this import.
- The climb's gate (interleaved A/B, the fork's build against the climbed one, RX 6800 / gfx1030): test-backend-ops
  7240/7240; LFM3-1.7B decode 183.6 -> 191.3 t/s; Qwen3.8-Flash-Next UD-IQ1_S with CPU experts decode 15.7 -> 16.5-17.3;
  Inkling-2-Mini through the preset decode 21.9 -> 30.3. Build: the README's command (unchanged).
- Substitution table: the six rows above plus `/mnt/nvme-cr-664g/CachyOS-Archive/models` -> `${NOTENSOR_MODELS}` and
  `/mnt/nvme-cr-664g` -> `${NOTENSOR_VOLUME}`; 0 file(s) templated in this import; leak scan: 0 operator paths.
- README rewritten to this release (30.11., the owner's review: "outdated ... should have a notice that currently this is outdated and repos like rdna boosts should give a better experience"): a notice at the top names stew675/llama-cpp-rdna-boosts and its measured lead over this release on the reference box (LFM3-1.7B decode 188.7 -> 220.1 tok/s; Qwen3.8-Flash-Next UD-IQ1_S with CPU experts 17.4 -> 31.1 tok/s at 12.8 GiB) with its terms (symmetric K/V cache types, no Inkling-2 on its current base); the headline and the model table carry this release's gate numbers; the expert-pool knob table was removed - those knobs live on the fork's sibling branch and are not in this tree; the earlier "18.2 tok/s vs 15.7 vanilla" claim (that sibling branch) is gone; the Inkling-2 preset is documented as this repository's living part.
