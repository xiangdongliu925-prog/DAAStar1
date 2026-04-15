from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.utils.metrics import parse_args
from src.utils.notebook import (
    get_dataloaders,
    construct_a_star,
    get_dataset_file_names,
)


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    raise TypeError(f"Cannot convert type {type(x)} to numpy array")


def _extract_first_start_goal(sample: dict):
    starts = sample["starts"]
    goals = sample["goals"]

    if starts.ndim == 3:
        start_map = starts[0]
    else:
        start_map = starts.squeeze()

    if goals.ndim == 3:
        goal_map = goals[0]
    else:
        goal_map = goals.squeeze()

    start_xy = np.argwhere(_to_numpy(start_map) > 0.5)
    goal_xy = np.argwhere(_to_numpy(goal_map) > 0.5)

    start_xy = tuple(start_xy[0]) if len(start_xy) > 0 else None
    goal_xy = tuple(goal_xy[0]) if len(goal_xy) > 0 else None
    return start_map, goal_map, start_xy, goal_xy


def _extract_gt_path(sample: dict):
    gt = sample["optimal_paths"]
    if gt.ndim == 3:
        gt = gt[0]
    else:
        gt = gt.squeeze()
    return gt


def _extract_paths(outputs):
    # 情况1：直接是带 .paths 的对象
    if hasattr(outputs, "paths"):
        return outputs.paths

    # 情况2：字典
    if isinstance(outputs, dict):
        if "paths" in outputs:
            return outputs["paths"]
        raise KeyError(f"dict output has no 'paths' key. keys={list(outputs.keys())}")

    # 情况3：tuple/list，逐个找带 .paths 的元素，或直接是 tensor 的元素
    if isinstance(outputs, (tuple, list)):
        for item in outputs:
            if hasattr(item, "paths"):
                return item.paths
        for item in outputs:
            if isinstance(item, torch.Tensor):
                return item
        raise TypeError(
            "tuple/list output does not contain an item with '.paths' or a Tensor. "
            f"element types={[type(x) for x in outputs]}"
        )

    raise TypeError(f"Unsupported model output type: {type(outputs)}")


@torch.no_grad()
def run_visualization(
    config_path: str = "./config.yaml",
    split: str = "test",
    num_images: int = 8,
    out_dir: str = "./viz_outputs",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = parse_args(config_file_path=config_path)
    config.enable_resume = True

    if getattr(config, "dataset_file_name", None) is None:
        dataset_file_names = get_dataset_file_names(config)
        if len(dataset_file_names) == 0:
            raise ValueError(
                f"No dataset_file_name found for dataset_name={config.dataset_name}"
            )
        config.dataset_file_name = dataset_file_names[0]
        print(f"Using dataset_file_name: {config.dataset_file_name}")

    model, resume_path = construct_a_star(config, return_resume_path=True)
    model = model.to(device)
    model.eval()

    data_loader = get_dataloaders(
        config,
        split=split,
        enable_train_shuffle=False,
        disable_random_start=False,
    )

    out_path = Path(out_dir) / config.dataset_name / config.method
    out_path.mkdir(parents=True, exist_ok=True)

    saved = 0
    for batch_idx, batch in enumerate(data_loader):
        maps = batch["maps"].to(device)
        starts = batch["starts"].to(device)
        goals = batch["goals"].to(device)

        print("maps.shape  =", tuple(maps.shape))
        print("starts.shape=", tuple(starts.shape))
        print("goals.shape =", tuple(goals.shape))

        # 当前 dataloader 返回的是 [B, 15, H, W]，这里固定取第一个候选
        if maps.ndim == 4 and maps.shape[1] > 1:
            print(f"[Fix] maps has {maps.shape[1]} channels, taking maps[:, :1]")
            maps = maps[:, :1]

        if starts.ndim == 4 and starts.shape[1] > 1:
            print(f"[Fix] starts has {starts.shape[1]} channels, taking starts[:, :1]")
            starts = starts[:, :1]

        if goals.ndim == 4 and goals.shape[1] > 1:
            print(f"[Fix] goals has {goals.shape[1]} channels, taking goals[:, :1]")
            goals = goals[:, :1]

        print("after fix:")
        print("maps.shape  =", tuple(maps.shape))
        print("starts.shape=", tuple(starts.shape))
        print("goals.shape =", tuple(goals.shape))

        outputs = model(maps, starts, goals)
        pred_paths = _extract_paths(outputs)
        pred_np_full = _to_numpy(pred_paths)

        batch_size = maps.shape[0]

        for i in range(batch_size):
            sample = {
                "maps": maps[i],
                "starts": starts[i],
                "goals": goals[i],
                "optimal_paths": batch["optimal_paths"][i],
            }

            map_tensor = sample["maps"]
            if map_tensor.ndim == 3:
                if map_tensor.shape[0] == 1:
                    base_map = _to_numpy(map_tensor[0])
                else:
                    base_map = _to_numpy(map_tensor[:3].permute(1, 2, 0))
                    base_map = (base_map - base_map.min()) / (
                        base_map.max() - base_map.min() + 1e-8
                    )
            else:
                base_map = _to_numpy(map_tensor)

            _, _, start_xy, goal_xy = _extract_first_start_goal(sample)
            gt_path = _extract_gt_path(sample)

            gt_np = _to_numpy(gt_path)
            if gt_np.ndim == 3:
                gt_np = gt_np[0]
            gt_np = gt_np.squeeze()

            pred_np = pred_np_full[i]
            if pred_np.ndim == 3:
                pred_np = pred_np[0]
            pred_np = pred_np.squeeze()

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            if base_map.ndim == 2:
                axes[0].imshow(base_map, cmap="gray")
            else:
                axes[0].imshow(base_map)
            axes[0].set_title("Map")
            if start_xy is not None:
                axes[0].scatter(start_xy[1], start_xy[0], s=50, marker="o", label="Start")
            if goal_xy is not None:
                axes[0].scatter(goal_xy[1], goal_xy[0], s=50, marker="x", label="Goal")
            axes[0].legend(loc="upper right", fontsize=8)
            axes[0].axis("off")

            if base_map.ndim == 2:
                axes[1].imshow(base_map, cmap="gray")
            else:
                axes[1].imshow(base_map)
            axes[1].imshow(np.ma.masked_where(gt_np < 0.5, gt_np), alpha=0.9)
            axes[1].set_title("Ground Truth Path")
            if start_xy is not None:
                axes[1].scatter(start_xy[1], start_xy[0], s=40, marker="o")
            if goal_xy is not None:
                axes[1].scatter(goal_xy[1], goal_xy[0], s=40, marker="x")
            axes[1].axis("off")

            if base_map.ndim == 2:
                axes[2].imshow(base_map, cmap="gray")
            else:
                axes[2].imshow(base_map)
            axes[2].imshow(np.ma.masked_where(gt_np < 0.5, gt_np), alpha=0.45)
            axes[2].imshow(np.ma.masked_where(pred_np < 0.5, pred_np), alpha=0.75)
            axes[2].set_title("Prediction vs GT")
            if start_xy is not None:
                axes[2].scatter(start_xy[1], start_xy[0], s=40, marker="o")
            if goal_xy is not None:
                axes[2].scatter(goal_xy[1], goal_xy[0], s=40, marker="x")
            axes[2].axis("off")

            ckpt_name = Path(resume_path).stem if resume_path is not None else "no_ckpt"
            save_file = out_path / f"{split}_b{batch_idx:03d}_i{i:02d}_{ckpt_name}.png"
            plt.tight_layout()
            plt.savefig(save_file, dpi=160, bbox_inches="tight")
            plt.close(fig)

            saved += 1
            if saved >= num_images:
                print(f"Saved {saved} images to: {out_path}")
                return

    print(f"Saved {saved} images to: {out_path}")


if __name__ == "__main__":
    run_visualization()