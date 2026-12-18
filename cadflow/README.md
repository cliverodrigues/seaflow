# CADFlow: GigaFlow principles applied to drawing-to-CAD

CADFlow is a prototype that moves OpenGigaFlow's recipe from driving to the
[CADGenBench](https://github.com/huggingface/cadgenbench) generation task (engineering drawing → valid STEP).
A batched C simulator generates parts procedurally and renders their 3-view drawings. A policy learns to rebuild
each part as an editable CSG feature tree, one operation per step, rewarded by geometry. No human CAD data is used.
At inference it proposes many programs and picks one with a verifier that needs only the input drawing, then exports
an exact B-rep STEP through CadQuery/OpenCascade.

It lives next to OpenGigaFlow and shares none of its code paths; `rng.h` is copied from `opengigaflow/ocean/drive/`.

## How each GigaFlow principle transfers

| GigaFlow (driving) | CADFlow (CAD) | Where |
|---|---|---|
| Fast batched C simulator, Python binding, zero allocation in `c_step` | 32³ bit-packed voxel CSG kernel; one step = rasterize op, boolean, re-render drawing, reward | `engine/cadflow.h` |
| Self-play, no human driving logs | Procedural part generator (base + bosses, pockets, through holes, slots, steps, mirrored features) provides unlimited targets with known programs | `generate_target` |
| Map augmentation (mirrored, scaled, sheared towns), random goals, dynamics noise | Random placement, size, axis and feature mix per part; single-body, connectivity and minimum-effect constraints | `sample_feature_op`, `try_append_target_op` |
| Minimal, mostly sparse reward | Reward = 10·ΔIoU − op cost − invalid-op penalty, plus a solved bonus | `apply_agent_op` |
| Reward conditioning: randomized weights fed to the policy, so one network covers many styles | Op-cost weight is sampled per episode and observed, so one network trades accuracy against program length (simpler feature trees); it is fixed at inference | `OBS_SCALAR_OP_COST` |
| Discrete action grid (longitudinal × lateral) | Factorized discrete action: op × shape × axis × 6 interval bins, decoded autoregressively | `policy.py` |
| PPO with advantage filtering (drop low-\|A\| transitions against an EMA of the batch max) | Same filter and the same defaults (β = 0.25, scale = 0.01) | `train.py: ppo_update` |
| Zero-shot transfer to nuPlan/CARLA through co-simulation adapters | Benchmark adapters: STEP → voxels → drawing; view images → drawing; program → STEP | `adapter.py`, `export.py` |
| Fail-fast validation of untrusted inputs, determinism | Config, external programs and drawings are validated in C; one seeded RNG per env; determinism is tested | `binding.c`, `tests/` |

Two additions that GigaFlow did not need:

- **Synthetic behavior cloning warm start.** The generator's own programs serve as teacher-forced demonstrations.
  This is still synthetic data, not human data. It stands in for GigaFlow's scale: with 4 CPU cores and no GPU,
  pure RL from scratch is too slow to show progress.
- **Test-time verifier.** For an external drawing the env switches its quality signal from voxel IoU (which needs
  ground truth) to *drawing match*: silhouette IoU plus edge recall with 1-pixel tolerance, comparing the rendered
  candidate with the input drawing. Best-of-N selection uses it, after checking that the candidate is a single
  valid solid once re-imported from STEP.

## Usage

```bash
cd cadflow && python setup.py build_ext --inplace --force && cd ..   # needs numpy, torch, cadquery
export PYTHONPATH=$PWD

python -m cadflow.train --run-dir runs/cadflow --bc-updates 1000 --ppo-updates 100 --start-max-feature-count 3
python -m cadflow.evaluate --checkpoint runs/cadflow/policy.pt --part-count 50 --candidate-count 32
python -m pytest -q cadflow/tests
```

From a drawing to a STEP file:

```python
from cadflow.adapter import drawing_from_view_images
from cadflow.export import export_step
from cadflow.infer import load_policy, propose_programs, select_program

drawing, pixels_per_voxel = drawing_from_view_images(top_img, front_img, side_img)
candidates = propose_programs(load_policy("runs/cadflow/policy.pt"), drawing, candidate_count=64, seed=0)
best = select_program(candidates)
export_step(best["ops"], "output.step", voxel_size_mm=pixels_per_voxel * mm_per_drawing_pixel)
```

## Results

RESULTS_PLACEHOLDER

## Limits and what it would take to compete on CADGenBench

This prototype has not been scored on CADGenBench. `huggingface.co` was blocked in the build session, so the
benchmark's drawings, formats and leaderboard were never seen. The numbers above come from held-out *synthetic*
parts. The main gaps, largest first:

1. **Drawing parsing.** Real drawings have title blocks, dimension lines, text, section views and dashed hidden
   lines. `drawing_from_view_images` assumes the three views are already cropped and cleaned, and it leaves the
   hidden-line channels empty. A view and line segmenter trained on rendered synthetic drawings (the same
   self-play trick, applied to the renderer) is the next piece to build.
2. **Dimensions.** Shape comes from the views, but absolute size and exact values come from the dimension text.
   An OCR or VLM pass that reads dimensions and snaps the program's intervals to them would make sizes exact
   rather than accurate to one voxel bin.
3. **Resolution and grammar.** 16 bins per axis, boxes and cylinders only. The benchmark parts need sketch
   profiles, revolves, fillets, chamfers and hole patterns. Each one is a new op in the C kernel and generator;
   bit-packed grids scale to 64³ (uint64 rows) at the same cost per row.
4. **Scale.** GigaFlow's robustness came from billions of simulated kilometres. The run here used about 2M
   transitions on CPU. The env already runs at 6–9k steps/s per core without the policy; the policy forward and
   backward passes were the bottleneck.
5. **Editing task.** CADFlow can reverse-engineer an input STEP into an editable feature tree
   (`step_to_drawing` → policy → `program_to_cadquery_script`), and an LLM could then apply the text edit to
   that script. This path is not implemented.

The most promising route to a competitive entry is probably a hybrid: a VLM reads the drawing and its dimensions,
CADFlow-style self-play supplies the training data and the verifier, and best-of-N search with exact-geometry
checks guarantees validity.
