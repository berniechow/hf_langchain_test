# Hugging Face + LangChain GPU Test

This workspace contains `test_hg_pipeline.py` — a small script to verify whether GPU acceleration is working correctly for Hugging Face Transformers and LangChain.

## Quick Start

### 1. Install PyTorch with CUDA support

Visit [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) and select your CUDA version. Then run the install command provided. For example:

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1
```

### 2. Install other dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the test

```bash
python test_hg_pipeline.py
```

To also test LangChain integration:

```bash
python test_hg_pipeline.py --langchain
```

## What the script checks

- **Environment**: Prints versions of Python, `torch`, `transformers`, and `langchain`.
- **CUDA status**: Checks `torch.cuda.is_available()` and reports device count, current device, and device name.
- **Transformers pipeline**: Builds a small text-classification pipeline (DistilBERT by default) and runs inference on GPU if available.
- **Inference timing**: Reports pipeline load time and inference latency to help identify performance bottlenecks.
- **Device placement**: Detects which device (CPU/CUDA) the model parameters are stored on.
- **LangChain integration** (with `--langchain`): Wraps the transformers pipeline with LangChain's LLM interface and exercises the wrapper to verify compatibility.

## Command-line options

```bash
python test_hg_pipeline.py [--model MODEL] [--task TASK] [--text TEXT] [--langchain]
```

- `--model`: Hugging Face model name (default: `distilbert-base-uncased-finetuned-sst-2-english`).
- `--task`: Transformers task (default: `text-classification`, options: `text-classification`, `sentiment-analysis`, `text-generation`).
- `--text`: Input text for inference (default: `"The movie was absolutely wonderful!"`).
- `--langchain`: Enable LangChain wrapper test.

## Troubleshooting

### CUDA not detected

If `torch.cuda.is_available()` is `False`:

- Verify NVIDIA drivers are installed: `nvidia-smi` should list your GPU.
- Reinstall `torch` with the correct CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).
- Check that `CUDA_HOME` environment variable points to your CUDA installation (if applicable).

### Pipeline runs on CPU despite CUDA being available

- The script prints `Detected model param device:` — confirm it reports a CUDA device (e.g., `cuda:0`).
- If it reports CPU, the transformers pipeline may not have been moved to GPU. Ensure the install command at step 1 used a CUDA-enabled `torch` wheel.

### LangChain wrapper test is skipped

- The script will automatically use a local fallback wrapper if LangChain is installed but the official wrapper isn't available.
- If you see "LangChain not available", ensure `langchain` was installed via `pip install -r requirements.txt`.

## Expected output

A successful run should show:

```
--- Environment ---
Python: 3.12.x ...
torch: 2.9.1+cu128
transformers: 4.57.1
langchain: 1.0.x
CUDA available: True
CUDA device count: 1
CUDA device name(0): NVIDIA ...

--- Building transformers pipeline ...
Device set to use cuda:0
Pipeline built in X.XXs
Detected model param device: cuda:0
Model parameters stored on CUDA: True
Output: [{'label': 'POSITIVE', 'score': 0.999...}]
Inference time: X.XXXs
```
