# vLLM-Tests

A comprehensive testing and benchmarking suite for vLLM (Very Large Language Model) inference server deployments.

## Overview

This repository contains scripts and tools for:
- Setting up vLLM servers
- Running performance benchmarks
- Testing API endpoints
- Monitoring GPU utilization and memory usage

## Contents

### Python Scripts

- **`benchmarking.py`** - Comprehensive benchmarking tool that measures:
  - Time to First Token (TTFT)
  - Tokens per second throughput
  - GPU utilization and memory usage
  - Generates CSV reports with statistics

- **`test_vllm.py`** - Chat API testing script with:
  - Model listing functionality
  - Response validation
  - Comprehensive error handling
  - Support for various API parameters

- **`chat_testing.py`** - Simple chat completion testing client for quick API validation

### Shell Scripts

- **`server_setup.sh`** - Automated Ubuntu server setup script
  - Installs system dependencies
  - Sets up Python environment
  - Installs vLLM and required packages
  - Installs Hugging Face CLI

- **`launch_vllm.sh`** - vLLM server launcher with:
  - Process management (start/stop/status)
  - Configurable parameters
  - GPU memory management
  - Multi-GPU support

## Prerequisites

- Ubuntu/Debian-based system
- Python 3.8 or higher
- NVIDIA GPU with CUDA support (recommended)
- CUDA drivers installed

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/maynard242/vLLM-Tests.git
   cd vLLM-Tests
   ```

2. Run the server setup script (requires sudo):
   ```bash
   sudo ./server_setup.sh
   ```

3. Or install dependencies manually:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Starting a vLLM Server

```bash
./launch_vllm.sh --model aisingapore/Gemma-SEA-LION-v3-9B-IT
```

With custom parameters:
```bash
./launch_vllm.sh --model meta-llama/Llama-2-7b-chat-hf \
  --max-model-len 4096 \
  --port 8001 \
  --gpu-memory-utilization 0.95
```

Check server status:
```bash
./launch_vllm.sh --status
```

Stop the server:
```bash
./launch_vllm.sh --stop
```

### Running Benchmarks

Basic benchmark:
```bash
python benchmarking.py --model aisingapore/Gemma-SEA-LION-v3-9B-IT
```

Custom benchmark configuration:
```bash
python benchmarking.py \
  --model meta-llama/Llama-2-7b-chat-hf \
  --max-tokens 512 \
  --num-runs 10 \
  --output custom_results.csv
```

### Testing the Chat API

Test with default model:
```bash
python test_vllm.py --model aisingapore/Gemma-SEA-LION-v3-9B-IT
```

List available models:
```bash
python test_vllm.py --list-models
```

Custom message:
```bash
python test_vllm.py \
  --model meta-llama/Llama-2-7b-chat-hf \
  --message "Explain quantum computing" \
  --max-tokens 256
```

## GPU Directories

The repository includes directories for different GPU configurations:
- `A100/` - NVIDIA A100 GPU configurations
- `H100/` - NVIDIA H100 GPU configurations
- `L40S/` - NVIDIA L40S GPU configurations

## Benchmark Metrics

The benchmarking script measures:
- **TTFT (Time to First Token)**: Latency until first token generation
- **Throughput**: Tokens generated per second
- **Generation Time**: Total time for completion
- **GPU Utilization**: GPU usage percentage during inference
- **GPU Memory**: Total GPU memory allocated (in GB)

Results are saved to CSV with individual run data and summary statistics (mean and standard deviation).

## Configuration

All scripts support command-line arguments for configuration. Use `--help` with any script to see available options:

```bash
python benchmarking.py --help
python test_vllm.py --help
./launch_vllm.sh --help
```

## License

See LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
