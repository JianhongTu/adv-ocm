# Deepseek OCR Inference Docker

This folder contains Docker configuration for running Deepseek OCR inference with GPU support.

## Prerequisites

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU with CUDA 11.8 support
- Sufficient disk space for model weights and dependencies

## Building

Build the Docker image:

```bash
docker build -f docker/deepseek/Dockerfile.deepseek -t deepseek-ocr:latest .
```

## Running

### Using Docker Compose (Recommended)

Update `config.py` with your settings, then run:

```bash
cd docker/deepseek
docker-compose up
```

This will automatically:
- Mount the entire project directory
- Mount your local Hugging Face cache
- Run the batch OCR evaluation script

### Interactive Mode

```bash
docker run --gpus all -it \
  -v $(pwd):/app \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HOME=/root/.cache/huggingface \
  deepseek-ocr:latest /bin/bash
```

### Running Batch OCR Evaluation (Manual)

```bash
docker run --gpus all -it \
  -v $(pwd):/app \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HOME=/root/.cache/huggingface \
  deepseek-ocr:latest \
  python docker/deepseek/repo/DeepSeek-OCR-master/DeepSeek-OCR-vllm/run_dpsk_ocr_eval_batch.py
```

**Note:** 
- Update `docker/deepseek/config.py` with your `INPUT_PATH` and `OUTPUT_PATH` before running
- `-v ~/.cache/huggingface:/root/.cache/huggingface` mounts your local HF model cache to avoid re-downloading
- `-e HF_HOME=/root/.cache/huggingface` tells HuggingFace to use the mounted cache

## Installed Packages

### Core Dependencies
- PyTorch 2.6.0 (CUDA 11.8)
- vLLM 0.8.5 (CUDA 11.8)
- flash-attn 2.7.3

### Python Dependencies
See `requirements.txt` for the complete list of dependencies.

## Volumes

- `/app/demo_data` - Input demo data
- `/app/result` - Output results
- `/app/configs` - Configuration files

## Environment Variables

- `CUDA_VISIBLE_DEVICES` - GPU selection (default: 0)
- `NVIDIA_VISIBLE_DEVICES` - NVIDIA GPU visibility (default: all)

## Troubleshooting

### Out of Memory Errors
- Reduce batch size in configuration
- Use GPU memory optimization flags

### CUDA Not Found
- Verify NVIDIA Container Toolkit is installed
- Check `docker run --gpus` flag is used

### Slow Performance
- Ensure GPU driver is up-to-date
- Check `nvidia-smi` inside container
