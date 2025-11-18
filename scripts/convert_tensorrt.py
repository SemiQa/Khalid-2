#!/usr/bin/env python3
"""
TensorRT Model Conversion Script for NVIDIA Jetson

This script converts YOLO models to TensorRT engines for optimal performance on Jetson devices.

Usage:
    python convert_tensorrt.py --model best.pt --workspace 1 --half
    python convert_tensorrt.py --model yolo11s.pt --workspace 2 --no-half
"""

import argparse
import time
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO
from Chromify import *

# Initialize Chromify for colored console output
init()

def convert_to_tensorrt(
    model_path: str,
    workspace_gb: int = 1,
    half_precision: bool = True,
    output_path: Optional[str] = None,
    imgsz: int = 640,
    verbose: bool = True
) -> str:
    """
    Convert YOLO model to TensorRT engine
    
    Args:
        model_path: Path to the YOLO model (.pt file)
        workspace_gb: TensorRT workspace size in GB
        half_precision: Use FP16 precision for faster inference
        output_path: Custom output path (defaults to model_path with .engine extension)
        imgsz: Input image size for optimization
        verbose: Enable verbose logging
        
    Returns:
        Path to the generated TensorRT engine
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if output_path is None:
        output_path = model_path.with_suffix('.engine')
    else:
        output_path = Path(output_path)
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        error_text = "CUDA is not available. TensorRT conversion requires a GPU."
        print(gradient(Color("#FF0000"), Color("#AA0000"), error_text))
        raise RuntimeError(error_text)
    
    device_name = torch.cuda.get_device_name(0)
    device_info = f"Using GPU: {device_name}"
    print(gradient(Color("#00AA00"), Color("#00FF00"), device_info))
    
    # Load model
    loading_text = f"Loading model: {model_path.name}"
    print(gradient(Color("#0088FF"), Color("#00AAFF"), loading_text))
    
    model = YOLO(model_path)
    
    # Conversion parameters
    conversion_info = f"Converting to TensorRT - Workspace: {workspace_gb}GB, FP16: {half_precision}, Input Size: {imgsz}"
    print(gradient(Color("#FF8800"), Color("#FFAA00"), conversion_info))
    
    start_time = time.time()
    
    try:
        # Export to TensorRT
        exported_path = model.export(
            format='engine',
            half=half_precision,
            workspace=workspace_gb,
            imgsz=imgsz,
            verbose=verbose,
            device='cuda:0'
        )
        
        conversion_time = time.time() - start_time
        
        # Success message
        success_text = f"✓ TensorRT conversion completed in {conversion_time:.1f}s"
        print(gradient(Color("#00FF00"), Color("#00AA00"), success_text))
        
        # File size comparison
        original_size = model_path.stat().st_size / (1024*1024)
        engine_size = Path(exported_path).stat().st_size / (1024*1024)
        
        size_info = f"Original: {original_size:.1f}MB → TensorRT: {engine_size:.1f}MB"
        print(gradient(Color("#8800FF"), Color("#AA00FF"), size_info))
        
        return str(exported_path)
        
    except Exception as e:
        error_text = f"TensorRT conversion failed: {e}"
        print(gradient(Color("#FF0000"), Color("#AA0000"), error_text))
        raise


def benchmark_model(model_path: str, runs: int = 100, imgsz: int = 640):
    """
    Benchmark inference performance
    
    Args:
        model_path: Path to model file
        runs: Number of benchmark runs
        imgsz: Input image size
    """
    print(gradient(Color("#00AAFF"), Color("#0088FF"), f"Benchmarking {model_path} ({runs} runs)..."))
    
    model = YOLO(model_path)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, imgsz, imgsz).cuda()
    
    # Warmup
    for _ in range(10):
        _ = model.predict(dummy_input, verbose=False)
    
    # Benchmark
    torch.cuda.synchronize()
    start_time = time.time()
    
    for _ in range(runs):
        _ = model.predict(dummy_input, verbose=False)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / runs * 1000  # Convert to ms
    fps = 1000 / avg_time
    
    result_text = f"Average inference time: {avg_time:.2f}ms, FPS: {fps:.1f}"
    print(gradient(Color("#00FF88"), Color("#00AA66"), result_text))
    
    return avg_time, fps


def main():
    parser = argparse.ArgumentParser(description='Convert YOLO models to TensorRT engines')
    parser.add_argument('--model', type=str, required=True, help='Path to YOLO model (.pt file)')
    parser.add_argument('--workspace', type=int, default=1, help='TensorRT workspace size in GB (default: 1)')
    parser.add_argument('--half', dest='half_precision', action='store_true', default=True, help='Use FP16 precision (default: True)')
    parser.add_argument('--no-half', dest='half_precision', action='store_false', help='Disable FP16 precision')
    parser.add_argument('--output', type=str, help='Output path for TensorRT engine (default: model_name.engine)')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size for optimization (default: 640)')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark comparison')
    parser.add_argument('--runs', type=int, default=100, help='Number of benchmark runs (default: 100)')
    
    args = parser.parse_args()
    
    # Print banner
    banner = "🚀 YOLO TensorRT Converter for NVIDIA Jetson"
    print(gradient(Color("#FF6600"), Color("#FF9933"), banner))
    print("=" * 50)
    
    try:
        # Convert model
        engine_path = convert_to_tensorrt(
            model_path=args.model,
            workspace_gb=args.workspace,
            half_precision=args.half_precision,
            output_path=args.output,
            imgsz=args.imgsz
        )
        
        if args.benchmark:
            print("\n" + "=" * 50)
            print(gradient(Color("#FF8800"), Color("#FFAA00"), "Benchmark Comparison"))
            
            # Benchmark original model
            print("\n📊 Original model:")
            orig_time, orig_fps = benchmark_model(args.model, args.runs, args.imgsz)
            
            # Benchmark TensorRT engine
            print("\n⚡ TensorRT engine:")
            trt_time, trt_fps = benchmark_model(engine_path, args.runs, args.imgsz)
            
            # Performance improvement
            speedup = orig_time / trt_time
            fps_improvement = (trt_fps / orig_fps - 1) * 100
            
            improvement_text = f"🎯 Performance improvement: {speedup:.2f}x faster, {fps_improvement:.1f}% more FPS"
            print("\n" + gradient(Color("#00FF00"), Color("#00AA00"), improvement_text))
        
        print("\n" + "=" * 50)
        success_final = f"✅ Ready for deployment! Use: {engine_path}"
        print(gradient(Color("#00FF88"), Color("#00AA66"), success_final))
        
    except Exception as e:
        error_final = f"❌ Conversion failed: {e}"
        print(gradient(Color("#FF0000"), Color("#AA0000"), error_final))
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
