# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

**slime** is an LLM post-training framework for RL scaling that connects Megatron (training) with SGLang (inference/rollout). It provides high-performance training capabilities and flexible data generation workflows for reinforcement learning with language models.

## Architecture

### Core Components

- **training (Megatron)**: Main training process that reads from Data Buffer and syncs parameters to rollout module
- **rollout (SGLang + router)**: Generates new data (including rewards/verifier outputs) and stores in Data Buffer
- **data buffer**: Bridge module managing prompt initialization, custom data, and rollout generation methods

### Directory Structure

- `slime/backends/`: Backend implementations (Megatron, FSDP, SGLang utilities)
- `slime/ray/`: Ray-based distributed actors and utilities
- `slime/rollout/`: Rollout implementations, reward models, generation hub
- `slime/router/`: Routing middleware (radix tree, etc.)
- `slime/utils/`: Utilities for data, metrics, debugging, tensor operations
- `scripts/`: Training script templates and model configurations
- `examples/`: Various use cases (tool usage, multi-agent, search-augmented RL)
- `tests/`: Integration tests and CI utilities

## Development Commands

### Environment Setup

```bash
# Clone and install
git clone https://github.com/THUDM/slime.git
cd slime
pip install -e .

# Use recommended Docker environment
docker pull slimerl/slime:latest
docker run --rm --gpus all --ipc=host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -it slimerl/slime:latest /bin/bash
```

### Code Quality

```bash
# Install and run pre-commit checks
apt install pre-commit -y
pre-commit install
pre-commit run --all-files --show-diff-on-failure --color=always

# Manual formatting (configured in pyproject.toml)
isort slime/
black slime/
ruff check slime/
```

### Model Weight Conversion

```bash
# Load model configuration (example: GLM4-9B)
source scripts/models/glm4-9B.sh

# Convert HF to Megatron format
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/models/GLM-Z1-9B-0414 \
    --save /root/GLM-Z1-9B-0414_torch_dist
```

### Training Execution

```bash
# Basic training command structure
python -u train.py \
  --slime-config configs/sft.yaml \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 \
  --hf-checkpoint /root/models/MODEL_NAME \
  --ref-load /root/MODEL_torch_dist \
  [training-specific-args]
```

### Testing

```bash
# Run integration tests
python tests/test_qwen3_4B_ppo.py

# Run with pytest (configured in pyproject.toml)
pytest --verbose --durations=0 --strict-markers

# GPU locking utility for CI
python tests/ci/gpu_lock_exec.py [command]
```

### Debugging Tools

```bash
# Debug rollout only (inference part)
python train.py --debug-rollout-only [other-args]

# Debug training only
python train.py --debug-train-only [other-args]

# Save/load debug rollout data
python train.py --save-debug-rollout-data /path/debug/data_{rollout_id}.pt
python train.py --load-debug-rollout-data /path/debug/data_{rollout_id}.pt
```

## Common Arguments

slime uses three categories of arguments:

1. **Megatron arguments**: All Megatron arguments are supported (e.g., `--tensor-model-parallel-size 2`)
2. **SGLang arguments**: Prefixed with `--sglang-` (e.g., `--sglang-mem-fraction-static`)
3. **slime-specific arguments**: Defined in `slime/utils/arguments.py`

Key slime arguments include:
- `--actor-num-nodes/gpus-per-node`: Training GPU configuration
- `--rollout-num-gpus`: Inference GPU count
- `--colocate`: Share GPUs between training and inference
- `--offload`: CPU offloading options

## Model Support

Supported model families:
- **Qwen3 series**: Qwen3Next, Qwen3MoE, Qwen3, Qwen2.5
- **DeepSeek V3 series**: DeepSeek V3, V3.1, DeepSeek R1
- **GLM series**: GLM-4, GLM-4.5, GLM-4.5-355B-A32B
- **Llama 3**: Various sizes
- **MIMO, Kimi-K2, Moonlight**: Specialized models

Configuration files available in `scripts/models/` directory.

## Debugging Tips

### Precision Alignment

- Check if `log_probs` and `ref_log_probs` are equal (KL divergence = 0) in first step
- Verify generated rollouts are coherent
- Use `--attention-backend flash` for Transformer Engine stability
- Enable `--moe-permute-fusion` for Mixture of Experts models

### Performance Issues

- Monitor rollout stats for gradient norms and KL divergence
- Use separate debugging modes for training vs inference components
- Check parameter loading logs for successful checkpoint loading
- Verify tensor parallel configuration matches model setup

## Examples and Use Cases

- **Tool Usage**: `examples/retool/` - Function calling and tool integration
- **Multi-Agent**: `examples/multi_agent/` - Agent-based training systems
- **Search-Augmented RL**: `examples/search-r1/` - Search-enhanced generation
- **Formal Math**: `examples/formal_math/` - Mathematical reasoning
- **Low Precision**: `examples/low_precision/` - FP8 training support

Each example includes setup instructions and specific configuration files.