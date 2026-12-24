# RoboColiseum 2.0 EEF64

This package trains and serves the XR0 EEF64 policy for the fixed 50-task RoboColiseum 2.0 interface. It supports seven control profiles and routes requests by the official `task_name` together with robot and end-effector identity.

## Model and protocol

The policy input is the current head, left-hand and right-hand RGB images, the official prompt, the bound 64-dimensional physical state and the robot-profile identity text. The model predicts a 30-by-64 action chunk with five Euler integration steps. Task metadata selects routing, normalization, masks, IK geometry and output channels. It is not added to the model input.

The 50 task routes are in `xr0/assets/robocoliseum2/official_task_routes.json`. The geometry binding is `xr0/assets/robocoliseum2/runtime_binding.json`. It pins robot models, joint names, limits, TCP frames, units and geometry metadata. Its `qualified` field remains false, so a live service requires a deployment scope that binds the current worker assets and qualification evidence. The five tasks added for the newer backends use the existing `g2_wuji` profile and preserve 20 source channels per hand.

The compatibility layer accepts the audited legacy robot and end-effector labels. G1 legacy numeric hand encoding is available only through the explicit `--legacy-g1-relabel-120` option. Unknown task names, mismatched identities, non-finite actions and wrong tensor dimensions are rejected.

## Dependencies and assets

Use Python 3.11 and the CUDA 12.8 PyTorch build. Install the pinned Python dependencies with `python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r xr0/assets/robocoliseum2/requirements.txt`.

AgiBot Genie Sim provides the native `ik_solver` 0.4.3 and its libraries.
Obtain the matching Python 3.11 build through the [RoboColiseum evaluation site](https://robocoliseum.ai).
See the [third-party notices](kinematics/THIRD_PARTY_NOTICES.md) for the
sources and licenses of the Python adapter.

Download the Xiaomi Robotics 0 pre-trained model at revision `50276c277f7d5c9b1a52fcecdea79045568c6916` and the Qwen3-VL-4B-Instruct processor assets at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`. Place them under the repository-relative paths recorded in `xr0/configs/robocoliseum2/h100_64gpu_8epoch.json`, or pass their installed paths to the inference server. Do not substitute another model revision or processor without rebuilding the weight and asset binding.

Use `xr0/tools/prepare_base.py` to download the pinned assets and generate
their manifests. Run it with the base revision and the default repository
for training. For the processor, pass `--repo Qwen/Qwen3-VL-4B-Instruct`
with its revision and `--metadata-only`. Set `--output` to the corresponding
base or processor directory in the training configuration.

Download the [epoch-6 step-351378 inference package](https://modelscope.cn/datasets/agibot_world/GenieSim3.0-Dataset/tree/master/checkpoints/xiaomi-robotics-0/robocoliseum2). Pass its `launch_config/stats.json` to the inference server. The export manifest binds the model to this statistics file.

The training configuration pairs `xr0/assets/robocoliseum2/training_index.json` with `xr0/assets/robocoliseum2/training_stats.json`. The index records 9,999 selected episodes, 16,343,613 frames and 14,992,024 sampleable starts. Place the matching dataset under `xr0/assets/datasets/geniesim4_data_v2`. For a different dataset or sample selection, generate a matching training index and statistics. The original DeepSpeed optimizer shards and trainer state are retained separately. To resume the original run, use its complete checkpoint and matching training release, configuration, and data.

## Train

The 64-GPU training config uses global batch size 256 and trains for eight epochs. Submit the command from the repository root as the scheduler job entry point. Set `MASTER_ADDR` and the zero-based `NODE_RANK` on each allocated node. If the scheduler supplies the node number in `RANK`, export `NODE_RANK="${NODE_RANK:-${RANK:?job must provide a node rank}}"` before calling the launcher.

```bash
bash xr0/tools/launch_robocoliseum2_job.sh 64
```

Set `RUN_DIR` to a new shared output directory for each new run. Set `XR0_PYTHON` when the scheduler environment uses a named Python environment. The launcher sets a node-local extension cache under `/tmp` to avoid sharing compiler locks across nodes. A normal training run saves model, optimizer, scheduler, RNG and sampler state at the configured intervals and epoch boundaries.

## Export and serve

If the optional `xr0/tools/export_robocoliseum2_weights.py` is available, use it to export model weights from a complete DeepSpeed checkpoint. Keep the generated `complete.json` and `inference_manifest.json` with the safetensors file.

```bash
PYTHONPATH=xr0 python xr0/tools/export_robocoliseum2_weights.py \
  --checkpoint runs/training/step_000351378 \
  --output outputs/XR0-EEF64-epoch6-step351378
```

Start the WebSocket service with the matching model export, base assets, processor, statistics, geometry binding, routes and a scope manifest generated for the target worker deployment. Generate the deployment scope against the shipped geometry binding and actual target worker evidence. For an individual physical qualification trial started with `--qualification-manifest`, set `XR0_QUALIFICATION_WORKER_ROOT` to the absolute parent directory for the trial's isolated worker directory.

```bash
model_dir=checkpoints/xiaomi-robotics-0/robocoliseum2
PYTHONPATH=xr0 python xr0/tools/serve_robocoliseum2.py \
  --weights "$model_dir/epoch=06-step=351378.ckpt/checkpoint" \
  --base-assets xr0/assets/pretrained/Xiaomi-Robotics-0-Pretrain/50276c277f7d5c9b1a52fcecdea79045568c6916 \
  --processor-assets xr0/assets/pretrained/Qwen3-VL-4B-Instruct-processor/ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --stats "$model_dir/launch_config/stats.json" \
  --binding xr0/assets/robocoliseum2/runtime_binding.json \
  --routes xr0/assets/robocoliseum2/official_task_routes.json \
  --service-scope-manifest deployment/service_scope.json \
  --client-managed-cases --host 0.0.0.0 --port 19301 --output outputs/xr0-service
```

The server uses the official binary MessagePack WebSocket protocol. It returns finite 30-step actions and a measured-state hold for complete terminal requests. Model forward calls are serialized per service. CPU IK runs in a four-process `spawn` pool by default. The server logs requests and responses under the selected output directory.
