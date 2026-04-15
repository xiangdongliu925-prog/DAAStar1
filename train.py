# -------------------------------------------------------------------------------------------------------------
# File: train.py
# Project: DAA*: Deep Angular A Star for Image-based Path Planning
# Contributors:
#     Zhiwei Xu <zwxu064@gmail.com>
#
# Copyright (c) 2025 Zhiwei Xu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without
# limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial
# portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# -------------------------------------------------------------------------------------------------------------

import sys
import os
from copy import deepcopy
from datetime import datetime

import pytorch_lightning as pl
import pytz
import torch
import wandb
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}")

from eval import eval
from src.planner import MotionPlanning, NeuralAstar
from src.utils.metrics import parse_args
from src.utils.notebook import get_dataloaders, get_dataset_file_names, parse_folder_path
from src.utils.notebook import search_checkpoints
from src.utils.training import PlannerModule, set_global_seeds

# =============================================================================================================

def _load_model_weights_only(module, ckpt_path):
    print(
        f"Checkpoint {ckpt_path} contains only model weights. "
        f"Loading weights only and restarting optimizer state."
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    print(f"Loaded weights only. Missing keys: {len(missing)}, unexpected keys: {len(unexpected)}.")

# =============================================================================================================

def _fit_with_resume(trainer, module, train_loader, val_loader, resume_ckpt):
    if resume_ckpt is None:
        trainer.fit(module, train_loader, val_loader)
        return

    print(f"Found checkpoint: {resume_ckpt}")
    ckpt = torch.load(resume_ckpt, map_location="cpu")

    has_optimizer_state = False
    if isinstance(ckpt, dict):
        opt_states = ckpt.get("optimizer_states", None)
        has_optimizer_state = opt_states is not None and len(opt_states) > 0

    if has_optimizer_state:
        print(f"Resuming full training state from {resume_ckpt}")
        trainer.fit(module, train_loader, val_loader, ckpt_path=resume_ckpt)
    else:
        _load_model_weights_only(module, resume_ckpt)
        trainer.fit(module, train_loader, val_loader)

# =============================================================================================================

def main_unit(config):
    torch.set_float32_matmul_precision("high")

    set_global_seeds(config.seed)

    print(f"dataset_file_name: {config.dataset_file_name}")

    train_loader, val_loader, _ = get_dataloaders(config)

    if config.enable_motion_planning_lib:
        motion_planner = MotionPlanning(config)
    else:
        motion_planner = NeuralAstar(config)

    if config.dataset_name == "aug_tmpd":
        checkpoint_callback = ModelCheckpoint(
            save_weights_only=False,
            save_top_k=-1,
            every_n_epochs=1,
            save_last=True,
        )
    else:
        mode = "max"
        monitor_metrics = "valid/h_mean"

        checkpoint_callback = ModelCheckpoint(
            monitor=monitor_metrics,
            save_weights_only=False,
            mode=mode,
            save_top_k=3,
            every_n_epochs=1,
            save_last=True,
        )

    pid = os.getpid()
    logdir = f"{config.logdir}/{parse_folder_path(config)}_pid{pid}"

    if config.logger == "wandb" and not config.enable_motion_planning_lib:
        project_name = f"DAA_{config.dataset_name}"
        name = f"{config.now}_{config.method}_seed{config.seed}_pid{pid}"

        logger = WandbLogger(
            project=project_name,
            name=name,
            config={
                "learning_rate": config.params.lr,
                "epochs": config.params.num_epochs,
            },
            save_dir=logdir,
        )
    else:
        logger = None

    module = PlannerModule(motion_planner, config, wandb_logger=logger)

    trainer = pl.Trainer(
        logger=logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        log_every_n_steps=1,
        default_root_dir=logdir,
        max_epochs=config.params.num_epochs,
        callbacks=[checkpoint_callback],
        num_sanity_val_steps=0 if config.enable_motion_planning_lib else 2,
        check_val_every_n_epoch=config.params.num_epochs * 2 if config.enable_motion_planning_lib else 1,
    )

    print(config)

    resume_ckpt = None
    ckpt_files = search_checkpoints(config)
    if len(ckpt_files) >= 1:
        resume_ckpt = ckpt_files[-1]

    _fit_with_resume(trainer, module, train_loader, val_loader, resume_ckpt)

    if config.dataset_name in ["tmpd", "street", "warcraft", "pkmn", "sdd_intra"]:
        eval(config, split="test", batch_size=20)

    if logger is not None:
        wandb.finish()

# =============================================================================================================

def main():
    config_file_path = "./config.yaml"
    config = parse_args(config_file_path)

    if config.enable_motion_planning_lib:
        seeds = [0]
    else:
        if config.seed is None:
            seeds = [0] if (config.dataset_name == "aug_tmpd") else [0, 1, 2]
        else:
            seeds = [config.seed]

    if config.dataset_name is None:
        dataset_names = ["street", "tmpd", "mpd", "sdd_inter", "sdd_intra", "warcraft", "pkmn"]
    else:
        dataset_names = [config.dataset_name]
        sdd_test_scene_types = [config.sdd.test_scene_type]

    for seed in seeds:
        for dataset_name in dataset_names:
            config_modified = deepcopy(config)
            config_modified.dataset_name = dataset_name
            config_modified.seed = seed
            config_modified.now = pytz.utc.localize(datetime.now()).astimezone(
                pytz.timezone("Australia/Sydney")
            ).strftime("%Y%m%d-%H%M%S")
            dataset_file_names = get_dataset_file_names(config_modified)

            for dataset_file_name in dataset_file_names:
                if dataset_name.find("sdd") > -1:
                    for test_scene_type in sdd_test_scene_types:
                        test_scene_list = config.sdd.test_scene_dict[test_scene_type]

                        for test_scene in test_scene_list:
                            config_modified.sdd.test_scene_type = test_scene_type
                            config_modified.sdd.test_scene = test_scene
                            config_modified.dataset_file_name = dataset_file_name

                            config_modified = parse_args(config=config_modified)

                            ckpt_files = search_checkpoints(config_modified)
                            if len(ckpt_files) >= 1:
                                print(f"!!!Found checkpoint {ckpt_files[-1]}, will resume training.")

                            main_unit(config_modified)

                        if test_scene_type == "inter":
                            eval(config_modified, split="test", batch_size=20)
                else:
                    config_modified.dataset_file_name = dataset_file_name
                    config_modified = parse_args(config=config_modified)

                    ckpt_files = search_checkpoints(config_modified)
                    if len(ckpt_files) >= 1:
                        print(f"!!!Found checkpoint {ckpt_files[-1]}, will resume training.")

                    main_unit(config_modified)

            if config.dataset_name == "mpd":
                eval(config_modified, split="test", batch_size=20)

# =============================================================================================================

if __name__ == "__main__":
    main()