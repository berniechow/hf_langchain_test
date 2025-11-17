#!/usr/bin/env python3
"""Quick GPU check for Hugging Face Transformers and LangChain.

Usage:
  python test_hg_pipeline.py

The script will:
 - Print environment info (torch/transformers/langchain versions)
 - Check CUDA availability and device info
 - Create a small transformers pipeline and run a short inference on GPU (if available)
 - Optionally wrap the pipeline with LangChain's `HuggingFacePipeline` (if langchain is installed)

The script is defensive: if packages are missing it will print a warning and continue.
"""

import argparse
import time
import sys
from typing import Optional

try:
	import torch
except Exception as e:
	print(f"Error importing torch: {e}")
	raise

try:
	import transformers
	from transformers import pipeline
except Exception:
	transformers = None

try:
	# langchain imports vary by version; attempt to import the common wrapper
	from langchain.llms import HuggingFacePipeline as LC_HuggingFacePipeline
	import langchain
except Exception:
	LC_HuggingFacePipeline = None
	langchain = None

# Fallback: provide a small LangChain-compatible wrapper around a transformers pipeline
# This ensures the test can exercise a LangChain-style LLM even if the installed
# langchain package doesn't export `HuggingFacePipeline` at the expected location.
class _LocalHuggingFacePipelineFallback:
	def __init__(self, pipeline):
		self.pipeline = pipeline

	def __call__(self, prompt, **kwargs):
		# Call the transformers pipeline and normalize common return shapes to a string
		try:
			out = self.pipeline(prompt, **kwargs)
		except TypeError:
			out = self.pipeline(prompt)

		# Normalize output
		if isinstance(out, list) and len(out) > 0:
			first = out[0]
			if isinstance(first, dict):
				for key in ("generated_text", "text", "label", "output_text"):
					if key in first:
						return first[key]
			return str(out)

		if isinstance(out, dict):
			for key in ("generated_text", "text", "label", "output_text"):
				if key in out:
					return out[key]
			return str(out)

		return str(out)


def version_of(obj) -> str:
	try:
		return getattr(obj, "__version__", "unknown")
	except Exception:
		return "unknown"


def print_env():
	print("--- Environment ---")
	print(f"Python: {sys.version.splitlines()[0]}")
	print(f"torch: {version_of(torch)}")
	print(f"transformers: {version_of(transformers)}")
	print(f"langchain: {version_of(langchain)}")
	try:
		print(f"CUDA available (torch.cuda.is_available): {torch.cuda.is_available()}")
		if torch.cuda.is_available():
			print(f"CUDA device count: {torch.cuda.device_count()}")
			print(f"Current device: {torch.cuda.current_device()}")
			try:
				print(f"CUDA device name(0): {torch.cuda.get_device_name(0)}")
			except Exception:
				pass
	except Exception as e:
		print(f"Failed to query CUDA: {e}")


def build_and_test_pipeline(model_name: str, task: str, device: int, text: str):
	if transformers is None:
		print("transformers is not installed. Skipping pipeline test.")
		return

	print(f"\n--- Building transformers pipeline (task={task}, model={model_name}, device={device}) ---")
	try:
		start = time.time()
		pipe = pipeline(task, model=model_name, device=device)
		build_time = time.time() - start
		print(f"Pipeline built in {build_time:.2f}s")
	except Exception as e:
		print(f"Failed to build pipeline: {e}")
		return

	# Attempt to detect the model and parameter device
	model_device = None
	try:
		model_obj = getattr(pipe, "model", None)
		if model_obj is not None:
			# Some models are not torch modules (e.g., TF); handle gracefully
			for p in model_obj.parameters():
				model_device = p.device
				break
	except Exception:
		model_device = None

	print(f"Detected model param device: {model_device}")

	# Run a short inference and time it
	print("Running a short inference to verify device usage and measure time...")
	try:
		t0 = time.time()
		out = pipe(text, truncation=True)
		t1 = time.time()
		print(f"Output: {out}")
		print(f"Inference time: {t1 - t0:.3f}s")
	except Exception as e:
		print(f"Inference failed: {e}")

	# If model_device is available, check whether it's a CUDA device
	if model_device is not None:
		is_cuda = str(model_device).startswith("cuda")
		print(f"Model parameters stored on CUDA: {is_cuda}")


def test_langchain_wrapper(pipe, text: str):
	# Prefer the official LangChain wrapper when available
	if LC_HuggingFacePipeline is not None:
		print("\n--- Wrapping pipeline with LangChain HuggingFacePipeline and calling it ---")
		try:
			lc = LC_HuggingFacePipeline(pipeline=pipe)
			out = lc(text)
			print(f"LangChain wrapper output: {out}")
			return
		except Exception as e:
			print(f"LangChain HuggingFacePipeline call failed: {e}")

	# If langchain is installed but the expected wrapper isn't available, use the local fallback.
	if langchain is not None:
		print("\n--- LangChain wrapper not found; using local fallback wrapper and calling it ---")
		try:
			lc = _LocalHuggingFacePipelineFallback(pipe)
			out = lc(text)
			print(f"LangChain fallback wrapper output: {out}")
			return
		except Exception as e:
			print(f"Local LangChain fallback wrapper failed: {e}")

	print("LangChain not available. Skipping LangChain wrapper test.")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english", help="Model name to test")
	parser.add_argument("--task", default="text-classification", choices=["text-classification", "sentiment-analysis", "text-generation"], help="Transformers task for pipeline")
	parser.add_argument("--text", default="The movie was absolutely wonderful!", help="Text or prompt to use for the quick test")
	parser.add_argument("--langchain", action="store_true", help="Also test wrapping the pipeline with LangChain (if installed)")
	args = parser.parse_args()

	print_env()

	cuda_ok = False
	try:
		cuda_ok = torch.cuda.is_available()
	except Exception:
		cuda_ok = False

	device = 0 if cuda_ok else -1

	build_and_test_pipeline(args.model, args.task, device, args.text)

	if args.langchain and transformers is not None:
		try:
			# Recreate pipeline object to pass to langchain wrapper
			pipe = pipeline(args.task, model=args.model, device=device)
			test_langchain_wrapper(pipe, args.text)
		except Exception as e:
			print(f"Failed to create pipeline for LangChain wrapper: {e}")


if __name__ == "__main__":
	main()
