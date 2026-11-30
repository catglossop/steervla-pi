# `steerpi` branch — handover notes

`steerpi` is a fork of [openpi](https://github.com/Physical-Intelligence/openpi) kept close to upstream. On top of
upstream it adds:

1. **SteerVLA / Pi0CoT:** driving policies with chain-of-thought reasoning and subtasks, plus knowledge insulation.
2. **Gemma 3 4B** as a selectable VLM backbone, alongside PaliGemma.
3. **ABC bimanual sim:** a training config, dataset, held-out MSE evals and asynchronous simulator evals for
   [ABC](https://github.com/amazon-far/abc). This is the work being handed over.

`CLAUDE.md` holds the architecture reference (transform pipeline, configs, fork-specific gotchas). This file covers
the current state, how to reproduce it on a new machine, and what is still open.

---

## 1. Branch history

| Commit range | What |
|---|---|
| merge of PR #5 (`steerpi-sync`) | Synced with openpi `upstream/main`; kept knowledge insulation (KI) and the hierarchical CoT fixes; moved fork logic out of upstream code paths. |
| `Add Gemma 3 4B building blocks…`, `Selectable VLM backbone…` | Gemma 3 4B backbone for Pi0 / π₀.₅ / Pi0CoT / Pi0-FAST. |
| `ABC bimanual sim…` and later | ABC sim data conversion, config, evals, opt-in RTC. |

Work deliberately kept **off** this branch:

| Work | Branch |
|---|---|
| Full in-training SteerVLA eval/visualization | `steervla-cot-norm-compact-eval` |
| CSP | `tmrl` |
| Yay-robot / CAST configs | `yay-robot-configs` |
| VLM-activation exposure | `surya/expose-vlm-activations` |

To sync again with openpi:

```bash
git remote add upstream https://github.com/Physical-Intelligence/openpi.git   # once
git fetch upstream && git merge upstream/main
```

---

## 2. ABC sim task: status

**Goal:** train a policy on ABC's simulated bimanual data, conditioned on the task string plus the current
observation, with ABC's action setup: 30-step chunks at 30 Hz (1 s). Evaluate it periodically in the ABC simulator
with the OpenGL renderer, and offline with action-chunk MSE.

| Piece | Status |
|---|---|
| Data conversion (raw MCAP → LeRobot shards) | **Done.** 54,063 / 54,064 episodes; the one skipped episode is 4 steps long. |
| Norm stats (`pi05_gemma3_abc_sim`, 1M frames) | **Done.** |
| Config `pi05_gemma3_abc_sim` | **Done.** Verified end to end with tiny models (CPU smoke). |
| Offline MSE eval (`AbcActionMseEval`) | **Done.** Verified in the smoke run. |
| Async simulator eval (`AbcSimEval`, OpenGL/EGL) | **Done.** A real ABC rollout ran through the full worker path. |
| RTC (ABC-style action-prefix conditioning) | **Implemented, off by default.** Verified: a trained-with-prefix policy holds a given prefix exactly. |
| PaliGemma / CoT / KI regression | **Verified unchanged.** All configs resolve identically and tiny-model numerics are bit-identical. |
| **Full-size GPU run** (5.2B params, batch 256, FSDP 8, 448px) | **Not run yet.** GPUs were occupied. First thing to do (§5). |

---

## 3. Data

| | Path | Size |
|---|---|---|
| Raw episodes (MCAP) | `/raid/datasets/data/sim/<task>/episode_<uuid>/` | 189 GB |
| **Converted LeRobot shards** | **`/raid/users/cglossop/datasets/abc_sim_lerobot/`** | **266 GB** |
| Norm stats (copy inside the data dir) | `/raid/users/cglossop/datasets/abc_sim_lerobot/_norm_stats/pi05_gemma3_abc_sim/abc_sim/norm_stats.json` | — |

### Layout of the converted data

```
abc_sim_lerobot/
  train_0000 … train_0264/       # 265 LeRobot datasets ("shards"), ~200 episodes each
  val_0000 … val_0005/           # 6 held-out shards
    DONE                         # written last; shards without it are ignored (and redone by the converter)
    episodes_manifest.json       # per episode: uuid, task, prompt, length
    meta/  data/  videos/        # standard LeRobot v2 layout (AV1 video, GOP 2)
  CONVERSION_SUMMARY.json
  _norm_stats/                   # copy of the computed norm stats (see §4)
```

### Contents

| | |
|---|---|
| Splits | 52,979 train episodes (43.5M frames); 1,084 val episodes (0.9M frames, 4–147 per task). All 24 tasks are in both splits. The split is a deterministic uuid hash (2%). |
| Cameras | `observation.images.{top,left_wrist,right_wrist}` at native 224×168. Training resize-pads them to the model resolution (448). |
| State / action | `observation.state` / `action`: 14-D `[L joint1..6, L gripper, R joint1..6, R gripper]`, absolute joint targets, grippers in [0, 1]. |
| Clock | Resampled onto ABC's 30 Hz grid (causal floor indexing), exactly like ABC's `export_mcap.py`. |
| Prompt (`task`) | The task name with spaces, or the per-episode instruction from `randomization.json`. Directive tasks (e.g. `put_relative`: 1,836 distinct prompts) use the instruction; so does `ball_tray_balancing`. |
| Task id | `task_group` indexes `abc_sim_dataset.TASKS` and is used for per-task metrics. |

Verified against fresh decodes of the raw MCAPs: state and action chunks match exactly; video is about 42 dB PSNR.

Regenerating the data (about 5 h on 120 cores; resumable, since shards marked `DONE` are skipped):

```bash
uv sync --group abc
uv run --group abc examples/abc_sim/convert_abc_sim_to_lerobot.py \
    --raw-root /raid/datasets/data/sim --out-root <out_dir> --workers 120
```

---

## 4. Moving to a new machine

1. **Code:** `git clone`/`pull` the `steerpi` branch, then:

   ```bash
   GIT_LFS_SKIP_SMUDGE=1 uv sync --group rlds --group abc --python 3.11
   ```

2. **Data:** copy `abc_sim_lerobot/` (266 GB). If its path differs, point the code at it:

   ```bash
   export ABC_SIM_LEROBOT_ROOT=/path/to/abc_sim_lerobot
   ```

3. **Norm stats:** they are keyed by config name under `./assets/` (gitignored). Copy them in:

   ```bash
   mkdir -p assets/pi05_gemma3_abc_sim
   cp -r $ABC_SIM_LEROBOT_ROOT/_norm_stats/pi05_gemma3_abc_sim/abc_sim assets/pi05_gemma3_abc_sim/
   ```

4. **Gemma 3 weights:** `HF_TOKEN` must have accepted the Gemma license. `google/gemma-3-4b-pt` (about 8.6 GB) and its
   tokenizer download on first use.

5. **ABC simulator env** (only needed for the sim eval). ABC needs Python 3.12, mujoco 3.8 and torch 2.11, which
   conflict with openpi's env, so it gets its own venv:

   ```bash
   # ABC source: https://github.com/amazon-far/abc (used: main, downloaded 2026-11-25)
   mkdir -p ~/ref/abc && curl -sL https://github.com/amazon-far/abc/archive/refs/heads/main.tar.gz \
       | tar -xz -C ~/ref/abc --strip-components=1
   cd ~/ref/abc && UV_PROJECT_ENVIRONMENT=~/venvs/abc uv sync --python 3.12
   export VIRTUAL_ENV=~/venvs/abc
   # mjviser (an interactive viewer) pulls in mujoco-core 4.x, which breaks `import mujoco` 3.8; it isn't needed headless.
   uv pip uninstall mjviser mujoco-core
   uv pip install --reinstall mujoco==3.8.1 numpy==2.2.6
   # openpi's websocket client pins numpy<2; it works fine with numpy 2, so install it without deps.
   uv pip install --no-deps -e <steerpi repo>/packages/openpi-client
   uv pip install dm-tree msgpack pillow websockets
   # Scene assets for the default eval tasks (add tasks as needed; some names need the sim_ prefix):
   ~/venvs/abc/bin/python prepare.py --sim-task spell_cat conveyor_pick sim_pouring_beads \
       sim_turn_the_mug_right_side_up put_relative sim_hang_the_mug_on_the_mug_rack
   export ABC_PYTHON=~/venvs/abc/bin/python
   ```

   To check headless OpenGL: `MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<gpu>` must render. The file
   `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` must exist, otherwise rendering silently falls back to software Mesa.

---

## 5. Training and evaluation

```bash
export HF_TOKEN=...                     # Gemma 3 weights
export ABC_SIM_LEROBOT_ROOT=...         # if not the default path
export ABC_PYTHON=~/venvs/abc/bin/python
XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 uv run scripts/train.py pi05_gemma3_abc_sim --exp-name=<run> --overwrite
```

### Config `pi05_gemma3_abc_sim` (`src/openpi/training/misc/abc_sim_config.py`)

| | |
|---|---|
| Model | π₀.₅ on **Gemma 3 4B** at **448px**. The action expert (`gemma3_expert_1024`, about 0.86B params, 5.16B total) starts **from scratch**; there is no robot pretraining. |
| Inputs | 3 cameras × 256 image tokens, plus prompt and discretized state (128 tokens), plus 30 action tokens = 926 tokens. This stays inside Gemma 3's 1024-token sliding window, which is asserted. |
| Optimization | ABC's: AdamW(0.9, 0.95), weight decay 0.01, gradient clip 10, lr 1e-4 (1k warmup, cosine to 1e-5), 75k steps, batch 256, FSDP 8. |
| Dropout (training only, independent) | `prompt_dropout=0.1`, `top_camera_dropout`, `left_wrist_camera_dropout`, `right_wrist_camera_dropout` (0 by default). A dropped camera is zeroed and masked out of attention; a dropped prompt is `""`. |

### Periodic evals (`TrainConfig.periodic_evals`, run right after the checkpoint save at that step)

- **`AbcActionMseEval(interval=2000)`** → `val_mse/{task_prompt,no_prompt}/{1.0s,0.5s}/{mean,worst5,task/<task>}`.
  - A fixed set of 8 × 64 held-out frames.
  - MSE in raw joint space over the first 30 steps (1 s) or first 15 steps (0.5 s) of each chunk.
  - `worst5` is the mean of the 5 highest-error tasks.
  - `no_prompt` uses the same frames with the prompt dropped (the unconditional policy).
- **`AbcSimEval(interval=10000, gpu=7)`** → `sim_eval/{task_prompt,no_prompt}/{success,max_reward}/<task>`,
  `sim_eval/task_prompt/success_mean`, and `sim_eval/checkpoint_step`.
  - It **does not block training**. It launches `scripts/abc_sim_eval_worker.py` on `gpu`, which serves that step's
    checkpoint over websocket and runs `examples/abc_sim/sim_client.py` in the ABC venv. Rendering uses OpenGL
    (`camera_backend="mujoco"`, `MUJOCO_GL=egl`).
  - Results are logged on a later eval step, tagged with the checkpoint step they belong to. If a previous eval is
    still running, the new one is skipped (with a warning).
  - Defaults: 6 tasks (`spell_cat`, `conveyor_pick`, `pouring_beads`, `turn_the_mug_right_side_up`,
    `put_relative`, `hang_the_mug_on_the_mug_rack`), 4 worlds each, ABC's seed 20260511, and up to 236 chunks
    (about 120 s) per episode.
  - The loop follows ABC's `--no-rtc` mode: execute 15 of 30 actions, then replan.
  - The worker GPU is shared with training, so leave memory headroom (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.75`).
  - Logs and results go to `<run_dir>/sim_eval/<step>/{worker.log,results.json}`.
  - The worker can also be run by hand on any checkpoint (docstring of `scripts/abc_sim_eval_worker.py`).

### RTC (ABC's default eval mode), currently off

- **Enable:** `Pi0Config(action_prefix_max=8)` (as ABC) and `AbcSimEval(rtc=True)`.
- **Training:** a random clean prefix of 0–7 actions at flow time 0, excluded from the loss, using per-token adaRMS
  time.
- **Inference:** `ActionPrefixPolicy` (selected automatically for such checkpoints) holds the committed actions fixed.
- **Sim loop:** re-query 4 steps early, conditioned on the 4 committed actions.

### Hooks for other experiments

`training/periodic_eval.py` is generic: any object with `interval` and `run(ctx) -> dict` can go in
`periodic_evals`.

---

## 6. Open items and caveats

1. **Full-size GPU check not done.** Run ~30 steps of the real config first to confirm memory and throughput with
   both evals firing. Batch 256 / FSDP 8 at 448px is untested at scale; lower `batch_size` if it OOMs.
2. **Renderer gap:** the dataset was rendered with ABC's `mjwarp` ray-tracer, while eval uses OpenGL as requested.
   Expect some visual domain gap. `AbcSimEval(camera_backend="mjwarp")` switches back.
3. **MuJoCo version:** the data was recorded with MuJoCo 3.5; ABC (and our eval) runs 3.8. ABC notes that
   contact-heavy results shift.
4. **`multi_drawer_search`:** the sim changes the prompt mid-episode, but the dataset stores one prompt per episode.
   It is not in the default eval set.
5. **Cold start:** Gemma 3 has no robot-pretrained action expert, so expect slower early progress than a
   `pi05_base` fine-tune. Learning rate and warmup may need tuning.
6. **448 is an upsample** of the 224×168 frames. `image_resolution=224` (or 448 with fewer image tokens) is a
   cheaper option; any multiple of 224 works.
7. **Pre-existing, not ABC:** `pi05_steervla` / `pi0_steervla` / `pi0_fast_steervla` declare no datasets.
   Upstream's roboarena `paligemma_*_droid` configs are broken upstream as well.

---

## 7. Where things live

| | |
|---|---|
| Converter | `examples/abc_sim/convert_abc_sim_to_lerobot.py` |
| Dataset, task list, prompt rule | `src/openpi/training/abc_sim_dataset.py` |
| Transforms + dropout | `src/openpi/policies/abc_policy.py` |
| Data config | `AbcSimDataConfig` in `src/openpi/training/config.py` |
| Train config | `src/openpi/training/misc/abc_sim_config.py` |
| Evals | `src/openpi/training/abc_sim_eval.py`, `scripts/abc_sim_eval_worker.py`, `examples/abc_sim/sim_client.py` |
| RTC | `Pi0Config.action_prefix_max`, `pi0.py` (`compute_loss`, `sample_actions`), `policies/action_prefix_policy.py` |
| Gemma 3 | `models/backbone.py`, `gemma3_vision.py`, `gemma3_weights.py`, Gemma 3 options in `gemma.py` / `gemma_fast.py` |
| Tests | `training/abc_sim_test.py`, `models/backbone_test.py`, `models/gemma_test.py`, `models/gemma_fast_test.py`, `models/gemma3_weights_test.py` (manual, vs `transformers`) |
