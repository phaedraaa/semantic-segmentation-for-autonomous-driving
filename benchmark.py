import time
import torch
from thop import profile
import segmentation_models_pytorch as smp

from bisenet_train import BiSeNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_HEIGHT = 352
IMAGE_WIDTH = 640
NUM_CLASSES = 19  # 19 (semantic), 3 (drivable area), or 2 (lanes)
BATCH_SIZE = 1


def benchmark_model(
    model,
    model_name,
    input_size=(BATCH_SIZE, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
    warmup_iters=50,
    num_iterations=200,
):
    model = model.to(DEVICE)
    model.eval()

    dummy_input = torch.randn(input_size).to(DEVICE)

    # 1. Parameters & GFLOPs
    macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    gflops = (macs * 2) / 1e9  # Convert MACs to GFLOPs
    params_m = params / 1e6    # Convert to millions

    # 2. Inference Speed (FPS)
    print(f"[{model_name}] Warmup...")
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(dummy_input)

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    print(f"[{model_name}] Measuring FPS...")
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(dummy_input)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    end_time = time.time()

    avg_time_per_image = (end_time - start_time) / num_iterations
    fps = 1.0 / avg_time_per_image

    print("-" * 40)
    print(f"Model:      {model_name}")
    print(f"Parameters: {params_m:.2f} M")
    print(f"GFLOPs:     {gflops:.2f}")
    print(f"FPS:        {fps:.2f}")
    print("-" * 40)


if __name__ == "__main__":
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running benchmark on: {device_name} | Input: {BATCH_SIZE}x3x{IMAGE_HEIGHT}x{IMAGE_WIDTH}\n")

    unet = smp.Unet(
        encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=NUM_CLASSES
    )
    deeplab = smp.DeepLabV3(
        encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=NUM_CLASSES
    )
    bisenet = BiSeNet(num_classes=NUM_CLASSES)

    benchmark_model(unet, "U-Net (ResNet-34)")
    benchmark_model(deeplab, "DeepLabv3 (ResNet-34)")
    benchmark_model(bisenet, "BiSeNet (Hybrid, ResNet-18)")
