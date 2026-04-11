import torch

print("="*60)
print("GPU & CUDA AVAILABILITY CHECK")
print("="*60)

print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Device Count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"Current CUDA Device: {torch.cuda.current_device()}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")
    print(f"\n✅ GPU SUPPORT AVAILABLE - Training will be accelerated!")
else:
    print("\n❌ GPU NOT AVAILABLE - Training will use CPU only (slower)")

print("\n" + "="*60)
