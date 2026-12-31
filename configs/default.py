#!/usr/bin/env python3

# Copyright (without_goal+curr_emb) Facebook, Inc. and its affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Union

import numpy as np

from habitat import get_config as get_task_config
from habitat.config import Config as CN
import os

DEFAULT_CONFIG_DIR = "configs/"
CONFIG_FILE_SEPARATOR = ","
# -----------------------------------------------------------------------------
# EXPERIMENT CONFIG
# -----------------------------------------------------------------------------
_C = CN()

_C.VERSION = 'base'
_C.BASE_TASK_CONFIG_PATH = "configs/vistargetnav_gibson.yaml"
_C.TASK_CONFIG = CN()  # task_config will be stored as a config node
_C.CMD_TRAILING_OPTS = []  # store command line options as list of strings
_C.IL_TRAINER_NAME = "bc"
_C.RL_TRAINER_NAME = "ppo"
_C.ENV_NAME = "NavRLEnv"
_C.SIMULATOR_GPU_ID = 0
_C.TORCH_GPU_ID = 0
_C.VIDEO_OPTION = ["disk", "tensorboard"]

_C.TENSORBOARD_DIR = "data/logs/"
_C.VIDEO_DIR = "data/video_dir"
_C.EVAL_CKPT_PATH_DIR = "data/eval_checkpoints"  # path to ckpt or path to ckpts dir
_C.CHECKPOINT_FOLDER = "data/new_checkpoints"

_C.NUM_PROCESSES = 2
_C.NUM_VAL_PROCESSES = 0

_C.SENSORS = ["RGB_SENSOR", "DEPTH_SENSOR"]

_C.NUM_UPDATES = 100000000
_C.LOG_INTERVAL = 10
_C.LOG_FILE = "train.log"
_C.CHECKPOINT_INTERVAL = 50
_C.VIS_INTERVAL = 10

_C.POLICY = 'PointNavResNetPolicy'
_C.visual_encoder_type = 'unsupervised'
_C.WRAPPER = 'EnvWrapper'
_C.BC_WRAPPER = 'BCWrapper'
_C.DIFFICULTY = 'easy'
_C.NUM_GOALS = 1
_C.NUM_AGENTS = 1
_C.scene_data = 'gibson'
_C.OBS_TO_SAVE = ['panoramic_rgb', 'panoramic_depth', 'target_goal']
_C.noisy_actuation = True
_C.USE_AUXILIARY_INFO = True
# Camera horizontal field of view in degrees. <= 0 means use TASK_CONFIG yaml default (90).
_C.HFOV = -1.0

#----------------------------------------------------------------------------
# Base architecture config
_C.features = CN()
_C.features.visual_feature_dim = 256 #512
_C.features.action_feature_dim = 32
_C.features.time_dim = 8
_C.features.hidden_size = 256#512
_C.features.rnn_type = 'LSTM'
_C.features.num_recurrent_layers = 2
_C.features.backbone = 'resnet18'
_C.features.message_feature_dim = 32
#----------------------------------------------------------------------------
# Transformer

_C.transformer = CN()
_C.transformer.hidden_dim =256# 512
_C.transformer.dropout = 0.1
_C.transformer.nheads = 4
_C.transformer.dim_feedforward =512# 1024
_C.transformer.enc_layers = 2
_C.transformer.dec_layers = 1
_C.transformer.pre_norm = False
_C.transformer.num_queries = 1

# for memory module
_C.memory = CN()
_C.memory.embedding_size = 512
_C.memory.memory_size = 150
_C.memory.pose_dim = 5
_C.memory.need_local_memory = False
# Two-factor localization thresholds:
# - sim_th: cosine similarity threshold s_th
# - sim_dist_th (tau_1 = d_th): upper distance bound to validate a visual match (larger)
# - odom_dist_th (tau_2): tight spatial radius for odometry-only fallback (strictly smaller than sim_dist_th)
_C.memory.sim_th = 0.5
_C.memory.sim_dist_th = 1.5
_C.memory.odom_dist_th = 1.2
_C.memory.last_node_odom_dist_th = 1.0
_C.memory.last_node_sim_dist_th = 2.0

# Online odometry F_o configuration (offline BC training always uses ground-truth trajectory poses)
_C.odometry = CN()
_C.odometry.mode = 'action'  # choices: ['gt', 'action', 'vo']
_C.odometry.init_from_gt = True  # align t=0 frame to simulator start pose; False starts at origin [0, 0, 0]
_C.odometry.vo = CN()
_C.odometry.vo.model_name = 'vo_cnn_rgb_d_dd_top_down'
_C.odometry.vo.visual_backbone = 'resnet18'
_C.odometry.vo.visual_type = ['rgb', 'depth', 'discretized_depth', 'top_down_view']
_C.odometry.vo.hidden_size = 512
_C.odometry.vo.dropout_p = 0.2
_C.odometry.vo.discretize_depth = 'hard'
_C.odometry.vo.discretized_depth_channels = 10
_C.odometry.vo.regress_type = 'sep_act'  # choices: ['sep_act', 'unified_act']
_C.odometry.vo.mode = 'det'  # choices: ['det', 'rnd']
_C.odometry.vo.rnd_mode_n = 10
_C.odometry.vo.obs_transform = 'none'  # choices: ['none', 'resize', 'resize_crop']
_C.odometry.vo.vis_size_w = 341
_C.odometry.vo.vis_size_h = 192
_C.odometry.vo.pretrained = True
_C.odometry.vo.ckpt_forward = 'checkpoints/vo/act_forward.pth'
_C.odometry.vo.ckpt_left = 'checkpoints/vo/act_left_right_inv_joint.pth'
_C.odometry.vo.ckpt_right = 'checkpoints/vo/act_left_right_inv_joint.pth'
_C.odometry.vo.ckpt_all = ''

_C.saving = CN()
_C.saving.name = 'test'
_C.saving.log_interval = 100
_C.saving.save_interval = 500
_C.saving.eval_interval = 500
_C.record = False
_C.render = False

_C.RL = CN()

_C.RL.SUCCESS_MEASURE = "SUCCESS"
_C.RL.SUCCESS_DISTANCE = 1
_C.RL.REWARD_METHOD = 'progress'

_C.RL.SLACK_REWARD = -0.001
_C.RL.SUCCESS_REWARD = 10.0
_C.RL.COLLISION_REWARD = -0.001

_C.RL.PPO = CN()

_C.RL.PPO.clip_param=0.2
_C.RL.PPO.ppo_epoch=2
_C.RL.PPO.num_mini_batch=3
_C.RL.PPO.value_loss_coef=0.5
_C.RL.PPO.entropy_coef=0.01
_C.RL.PPO.lr=0.00001
_C.RL.PPO.eps=0.00001
_C.RL.PPO.max_grad_norm=0.2
_C.RL.PPO.num_steps = 64
_C.RL.PPO.use_gae=True
_C.RL.PPO.gamma=0.99
_C.RL.PPO.tau=0.95
_C.RL.PPO.use_linear_clip_decay=True
_C.RL.PPO.use_linear_lr_decay=True
_C.RL.PPO.reward_window_size=50
_C.RL.PPO.use_normalized_advantage=True
_C.RL.PPO.hidden_size = 256#512
_C.RL.PPO.pretrained_weights="epoch0017iter22500RL.pt"
_C.RL.PPO.rl_pretrained=False
_C.RL.PPO.il_pretrained=True
_C.RL.PPO.pretrained_encoder=False
_C.RL.PPO.train_encoder=True
_C.RL.PPO.reset_critic=False
_C.RL.PPO.backbone='resnet18'
_C.RL.PPO.rnn_type='LSTM'
_C.RL.PPO.num_recurrent_layers=2

_C.BC = CN()
_C.BC.lr = 0.00001
_C.BC.eps = 0.00001
_C.BC.max_grad_norm = 0.5
_C.BC.use_linear_clip_decay=True
_C.BC.use_linear_lr_decay=True
_C.BC.backbone= 'resnet18'
_C.BC.rnn_type= 'LSTM'
_C.BC.num_recurrent_layers=2
_C.BC.batch_size = 1
_C.BC.max_demo_length = 150
_C.BC.max_epoch = 1000#100
_C.BC.lr_decay = 0.5
_C.BC.num_workers = 0

def get_config(
    config_paths: Optional[Union[List[str], str]] = None,
    version = None,
    opts: Optional[list] = None,
    hfov: Optional[float] = None,
) -> CN:
    r"""Create a unified config with default values overwritten by values from
    `config_paths` and overwritten by options from `opts`.
    Args:
        config_paths: List of config paths or string that contains comma
        separated list of config paths.
        opts: Config options (keys, values) in a list (e.g., passed from
        command line into the config. For example, `opts = ['FOO.BAR',
        0.5]`. Argument can be used for parameter sweeping or quick tests.
        hfov: Optional external horizontal FOV in degrees. When provided,
        overrides RGB_SENSOR.HFOV and DEPTH_SENSOR.HFOV.
    """
    config = _C.clone()
    if config_paths:
        if isinstance(config_paths, str):
            if CONFIG_FILE_SEPARATOR in config_paths:
                config_paths = config_paths.split(CONFIG_FILE_SEPARATOR)
            else:
                config_paths = [config_paths]

        for config_path in config_paths:
            config.merge_from_file(config_path)

    config.TASK_CONFIG = get_task_config(config.BASE_TASK_CONFIG_PATH)
    config.TASK_CONFIG.defrost()
    if opts:
        coerced_opts = list(opts)
        for idx in range(0, len(coerced_opts) - 1, 2):
            key, val = coerced_opts[idx], coerced_opts[idx + 1]
            if key == "HFOV":
                coerced_opts[idx + 1] = float(val)
            elif key.endswith(".HFOV"):
                fval = float(val)
                coerced_opts[idx + 1] = int(fval) if fval.is_integer() else fval
        config.CMD_TRAILING_OPTS = coerced_opts
        config.merge_from_list(coerced_opts)
    if hfov is not None:
        config.HFOV = float(hfov)
    if config.HFOV > 0:
        hfov_val = int(config.HFOV) if float(config.HFOV).is_integer() else float(config.HFOV)
        config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV = hfov_val
        config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.HFOV = hfov_val
    else:
        config.HFOV = float(config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV)
    if version:
        config.VERSION = version

    if not os.path.exists('data'): os.mkdir('data')
    if not os.path.exists(config.TENSORBOARD_DIR): os.mkdir(config.TENSORBOARD_DIR)
    if not os.path.exists(config.VIDEO_DIR): os.mkdir(config.VIDEO_DIR)
    if not os.path.exists(config.EVAL_CKPT_PATH_DIR): os.mkdir(config.EVAL_CKPT_PATH_DIR)
    if not os.path.exists(config.CHECKPOINT_FOLDER): os.mkdir(config.CHECKPOINT_FOLDER)

    config.TENSORBOARD_DIR = os.path.join(config.TENSORBOARD_DIR, config.VERSION)
    config.VIDEO_DIR = os.path.join(config.VIDEO_DIR, config.VERSION)
    config.EVAL_CKPT_PATH_DIR = os.path.join(config.EVAL_CKPT_PATH_DIR, config.VERSION)
    config.CHECKPOINT_FOLDER = os.path.join(config.CHECKPOINT_FOLDER, config.VERSION)
    if not os.path.exists(config.TENSORBOARD_DIR): os.mkdir(config.TENSORBOARD_DIR)
    if not os.path.exists(config.VIDEO_DIR): os.mkdir(config.VIDEO_DIR)
    if not os.path.exists(config.EVAL_CKPT_PATH_DIR): os.mkdir(config.EVAL_CKPT_PATH_DIR)
    if not os.path.exists(config.CHECKPOINT_FOLDER): os.mkdir(config.CHECKPOINT_FOLDER)
    print(config,"configads")
    config.freeze()
    return config
