import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from unet_train import UNet, BDDSegDataset
from deeplab_train import create_deeplab_model
from bisenet_train import BiSeNet


def calculate_segmentation_metrics(preds, targets, num_classes, ignore_index=255):
    preds = preds.view(-1)
    targets = targets.view(-1)

    if ignore_index is not None:
        valid_mask = targets != ignore_index
        preds = preds[valid_mask]
        targets = targets[valid_mask]

    ious, precisions, recalls, f1_scores = [], [], [], []

    correct = (preds == targets).sum().item()
    total = targets.numel()
    pixel_acc = correct / total if total > 0 else 0.0

    eps = 1e-6

    for cls in range(num_classes):
        if cls == ignore_index:
            continue

        pred_inds = preds == cls
        target_inds = targets == cls

        tp = (pred_inds & target_inds).sum().item()
        fp = (pred_inds & ~target_inds).sum().item()
        fn = (~pred_inds & target_inds).sum().item()

        union = tp + fp + fn
        if union > 0:
            ious.append(tp / (union + eps))
        if (tp + fp) > 0:
            precisions.append(tp / (tp + fp + eps))
        if (tp + fn) > 0:
            recalls.append(tp / (tp + fn + eps))
        if (2 * tp + fp + fn) > 0:
            f1_scores.append(2 * tp / (2 * tp + fp + fn + eps))

    return {
        "Pixel_Accuracy": pixel_acc,
        "mIoU": np.mean(ious) if ious else 0.0,
        "Precision": np.mean(precisions) if precisions else 0.0,
        "Recall": np.mean(recalls) if recalls else 0.0,
        "F1_Score": np.mean(f1_scores) if f1_scores else 0.0,
    }


def evaluate_multiple_models(models_dict, test_loader, device, num_classes=19, ignore_index=255):
    """
    Evaluate multiple segmentation models on the same DataLoader.

    Args:
        models_dict: dict mapping model_name -> (model_instance, checkpoint_path)
        test_loader: PyTorch DataLoader for evaluation
        device: torch.device
        num_classes: number of segmentation classes
        ignore_index: label ID to ignore during metric computation
    """
    results = []

    for model_name, (model, weights_path) in models_dict.items():
        print(f"\nEvaluating model: {model_name}")

        checkpoint = torch.load(weights_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            model.load_state_dict(checkpoint["model_state"])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        total_iou = 0.0
        total_f1 = 0.0
        total_precision = 0.0
        total_recall = 0.0
        total_acc = 0.0
        num_batches = 0

        with torch.no_grad():
            for images, masks in tqdm(test_loader, desc=f"Testing {model_name}"):
                images, masks = images.to(device), masks.to(device)

                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs["out"]
                elif isinstance(outputs, tuple):
                    outputs = outputs[0]

                preds = torch.argmax(outputs, dim=1)

                metrics = calculate_segmentation_metrics(
                    preds, masks, num_classes=num_classes, ignore_index=ignore_index
                )

                total_acc += metrics["Pixel_Accuracy"]
                total_iou += metrics["mIoU"]
                total_precision += metrics["Precision"]
                total_recall += metrics["Recall"]
                total_f1 += metrics["F1_Score"]
                num_batches += 1

        avg_metrics = {
            "Model": model_name,
            "Pixel Accuracy": round(total_acc / num_batches, 4),
            "mIoU": round(total_iou / num_batches, 4),
            "Precision": round(total_precision / num_batches, 4),
            "Recall": round(total_recall / num_batches, 4),
            "F1-Score": round(total_f1 / num_batches, 4),
        }
        results.append(avg_metrics)

    df_results = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(df_results.to_string(index=False))

    return df_results


if __name__ == "__main__":
    NUM_CLASSES = 19
    IGNORE_LABEL = 255
    IMG_SIZE = (512, 256)
    BATCH_SIZE = 4

    VAL_IMG_DIR = "path/to/bdd100k/images/10k/val"
    VAL_MASK_DIR = "path/to/bdd100k/seg_maps/labels/val"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unet = UNet(n_classes=NUM_CLASSES)
    deeplab = create_deeplab_model(num_classes=NUM_CLASSES)
    bisenet = BiSeNet(num_classes=NUM_CLASSES)

    my_models = {
        "U-Net": (unet, "models/unet_best.pth"),
        "DeepLabv3": (deeplab, "models_deeplab/deeplab_best.pth"),
        "BiSeNet": (bisenet, "models_bisenet/bisenet_best.pth"),
    }

    id_to_idx = {i: i for i in range(NUM_CLASSES)}

    test_dataset = BDDSegDataset(
        img_dir=VAL_IMG_DIR,
        mask_dir=VAL_MASK_DIR,
        id_to_idx=id_to_idx,
        img_size=IMG_SIZE,
        augment=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    final_table = evaluate_multiple_models(
        my_models, test_loader, device, num_classes=NUM_CLASSES, ignore_index=IGNORE_LABEL
    )
    final_table.to_csv("model_comparison_results.csv", index=False)
