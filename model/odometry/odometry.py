"""Online Odometry (F_o) module supporting three selectable modes:
1. 'gt'     : directly reads simulator ground-truth (position, rotation).
2. 'action' : dead-reckoning by integrating discrete executed actions step-by-step.
3. 'vo'     : minimal drop-in Visual Odometry CNN from ICCV 2021 PointNav-VO.

Note: Offline BC training (BCWrapper) continues to use ground-truth trajectory poses directly.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import quaternion as q
import torch

from model.odometry.vo_model import PointNavVODropIn


def compute_global_state(
    prev_global_rot: Union[np.quaternion, np.ndarray],
    prev_global_pos: np.ndarray,
    local_delta_state: Sequence[float],
) -> Tuple[np.quaternion, np.ndarray]:
    """Integrate local SE(2) delta [dx, dz, dyaw] into Habitat global pose.

    Matches PointNav-VO's `compute_global_state`:
      v_2 = v_1 + R(q_1) * [dx, 0, dz]^T
      q_2 = q_1 * quat_from_rotvec([0, dyaw, 0])

    Args:
        prev_global_rot: np.quaternion or length-4 [w, x, y, z] array.
        prev_global_pos: length-3 [x, y, z] array.
        local_delta_state: [dx, dz, dyaw] (meters, meters, radians) in agent local frame
            (-z forward, +x right, +y up).

    Returns:
        (cur_global_rot (np.quaternion), cur_global_pos (np.ndarray shape (3,)))
    """
    if not isinstance(prev_global_rot, np.quaternion):
        prev_rot_q = q.from_float_array(np.asarray(prev_global_rot, dtype=np.float64))
    else:
        prev_rot_q = prev_global_rot

    dx, dz, dyaw = float(local_delta_state[0]), float(local_delta_state[1]), float(local_delta_state[2])
    local_pos = np.array([dx, 0.0, dz], dtype=np.float64)
    rot_mat = q.as_rotation_matrix(prev_rot_q)
    cur_global_pos = np.asarray(prev_global_pos, dtype=np.float64) + rot_mat @ local_pos

    delta_q = q.from_rotation_vector(np.array([0.0, dyaw, 0.0], dtype=np.float64))
    cur_global_rot = (prev_rot_q * delta_q).normalized()
    return cur_global_rot, cur_global_pos.astype(np.float32)


def resolve_action_name(
    action: Any,
    has_stop: bool = True,
    action_dict: Optional[Dict[int, str]] = None,
) -> str:
    """Resolve an action index / dict / string into canonical name:
    'stop', 'forward', 'left', or 'right'.
    """
    if isinstance(action, dict):
        action = action["action"]
    if isinstance(action, torch.Tensor):
        action = int(action.item())
    elif isinstance(action, np.generic):
        action = action.item()

    if isinstance(action, str):
        raw = action.upper()
    else:
        idx = int(action)
        if action_dict is not None and idx in action_dict:
            raw = str(action_dict[idx]).upper()
        elif has_stop:
            raw = {0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT"}[idx]
        else:
            raw = {0: "MOVE_FORWARD", 1: "TURN_LEFT", 2: "TURN_RIGHT"}[idx]

    if "STOP" in raw:
        return "stop"
    if "FORWARD" in raw:
        return "forward"
    if "LEFT" in raw:
        return "left"
    if "RIGHT" in raw:
        return "right"
    raise ValueError(f"Unrecognized action '{action}' (resolved raw='{raw}')")


def _to_numpy_batch(tensor_or_arr: Any, batch_size: int, dim: int) -> np.ndarray:
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_arr)
    arr = arr.astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, dim)
    assert arr.shape == (batch_size, dim), f"Expected {(batch_size, dim)}, got {arr.shape}"
    return arr.copy()


def _normalize_actions(actions: Any, batch_size: int) -> List[Any]:
    if isinstance(actions, dict):
        return [actions["action"]] * batch_size
    if isinstance(actions, (int, np.integer, str)):
        return [actions] * batch_size
    if isinstance(actions, torch.Tensor):
        flat = actions.detach().cpu().reshape(-1).tolist()
        return flat
    return list(actions)


class BaseOdometry:
    """Base interface for online odometry estimators in GraphWrapper."""

    def __init__(
        self,
        batch_size: int,
        init_from_gt: bool = True,
        has_stop: bool = True,
        action_dict: Optional[Dict[int, str]] = None,
    ):
        self.B = int(batch_size)
        self.init_from_gt = bool(init_from_gt)
        self.has_stop = bool(has_stop)
        self.action_dict = action_dict
        self.positions = np.zeros((self.B, 3), dtype=np.float32)
        self.rotations = np.zeros((self.B, 4), dtype=np.float32)
        self.rotations[:, 0] = 1.0  # identity quaternion [w=1, x=0, y=0, z=0]

    def _init_pose_for(self, b: int, obs_batch: Dict[str, Any]) -> None:
        if self.init_from_gt and "position" in obs_batch and "rotation" in obs_batch:
            gt_pos = _to_numpy_batch(obs_batch["position"], self.B, 3)
            gt_rot = _to_numpy_batch(obs_batch["rotation"], self.B, 4)
            self.positions[b] = gt_pos[b]
            self.rotations[b] = gt_rot[b]
        else:
            self.positions[b] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self.rotations[b] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def reset_at(self, b: int, obs_batch: Dict[str, Any]) -> None:
        self._init_pose_for(b, obs_batch)

    def reset(self, obs_batch: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        for b in range(self.B):
            self.reset_at(b, obs_batch)
        return self.positions.copy(), self.rotations.copy()

    def step(
        self,
        actions: Any,
        obs_batch: Dict[str, Any],
        done_list: Sequence[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class GroundTruthOdometry(BaseOdometry):
    """Mode 'gt': reads exact simulator ground-truth position and rotation."""

    def reset(self, obs_batch: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        self.positions = _to_numpy_batch(obs_batch["position"], self.B, 3)
        self.rotations = _to_numpy_batch(obs_batch["rotation"], self.B, 4)
        return self.positions.copy(), self.rotations.copy()

    def step(
        self,
        actions: Any,
        obs_batch: Dict[str, Any],
        done_list: Sequence[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.positions = _to_numpy_batch(obs_batch["position"], self.B, 3)
        self.rotations = _to_numpy_batch(obs_batch["rotation"], self.B, 4)
        return self.positions.copy(), self.rotations.copy()


class ActionIntegrationOdometry(BaseOdometry):
    """Mode 'action': dead-reckoning by integrating nominal discrete actions."""

    def __init__(
        self,
        batch_size: int,
        forward_step_size: float = 0.25,
        turn_angle_deg: float = 17.0,
        init_from_gt: bool = True,
        has_stop: bool = True,
        action_dict: Optional[Dict[int, str]] = None,
    ):
        super().__init__(
            batch_size=batch_size,
            init_from_gt=init_from_gt,
            has_stop=has_stop,
            action_dict=action_dict,
        )
        turn_rad = float(np.deg2rad(turn_angle_deg))
        self.action_deltas = {
            "stop": np.array([0.0, 0.0, 0.0], dtype=np.float32),
            "forward": np.array([0.0, -float(forward_step_size), 0.0], dtype=np.float32),
            "left": np.array([0.0, 0.0, +turn_rad], dtype=np.float32),
            "right": np.array([0.0, 0.0, -turn_rad], dtype=np.float32),
        }

    def step(
        self,
        actions: Any,
        obs_batch: Dict[str, Any],
        done_list: Sequence[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        action_list = _normalize_actions(actions, self.B)
        for b in range(self.B):
            if done_list[b]:
                self.reset_at(b, obs_batch)
                continue
            act_name = resolve_action_name(action_list[b], self.has_stop, self.action_dict)
            delta = self.action_deltas[act_name]
            cur_rot_q, cur_pos = compute_global_state(
                self.rotations[b], self.positions[b], delta
            )
            self.positions[b] = cur_pos
            self.rotations[b] = cur_rot_q.components.astype(np.float32)
        return self.positions.copy(), self.rotations.copy()


class VisualOdometryEstimator(BaseOdometry):
    """Mode 'vo': drop-in neural visual odometry F_o based on ICCV 2021 PointNav-VO."""

    def __init__(
        self,
        batch_size: int,
        vo_module: PointNavVODropIn,
        init_from_gt: bool = True,
        has_stop: bool = True,
        action_dict: Optional[Dict[int, str]] = None,
    ):
        super().__init__(
            batch_size=batch_size,
            init_from_gt=init_from_gt,
            has_stop=has_stop,
            action_dict=action_dict,
        )
        self.vo = vo_module
        self.prev_obs: List[Optional[Dict[str, torch.Tensor]]] = [None for _ in range(self.B)]

    @staticmethod
    def _slice_obs(obs_batch: Dict[str, Any], b: int) -> Dict[str, torch.Tensor]:
        rgb_key = "panoramic_rgb" if "panoramic_rgb" in obs_batch else "rgb"
        dep_key = "panoramic_depth" if "panoramic_depth" in obs_batch else "depth"
        rgb = obs_batch[rgb_key][b]
        dep = obs_batch[dep_key][b]
        rgb_t = rgb.detach().clone() if isinstance(rgb, torch.Tensor) else torch.as_tensor(rgb).clone()
        dep_t = dep.detach().clone() if isinstance(dep, torch.Tensor) else torch.as_tensor(dep).clone()
        return {"rgb": rgb_t, "depth": dep_t}

    def reset_at(self, b: int, obs_batch: Dict[str, Any]) -> None:
        super().reset_at(b, obs_batch)
        self.prev_obs[b] = self._slice_obs(obs_batch, b)

    def step(
        self,
        actions: Any,
        obs_batch: Dict[str, Any],
        done_list: Sequence[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        action_list = _normalize_actions(actions, self.B)
        for b in range(self.B):
            if done_list[b]:
                self.reset_at(b, obs_batch)
                continue
            cur_obs_b = self._slice_obs(obs_batch, b)
            if self.prev_obs[b] is None:
                self.reset_at(b, obs_batch)
                continue
            act_name = resolve_action_name(action_list[b], self.has_stop, self.action_dict)
            local_delta = self.vo.compute_local_delta_states_from_vo(
                self.prev_obs[b], cur_obs_b, act_name
            )
            cur_rot_q, cur_pos = compute_global_state(
                self.rotations[b], self.positions[b], local_delta
            )
            self.positions[b] = cur_pos
            self.rotations[b] = cur_rot_q.components.astype(np.float32)
            self.prev_obs[b] = cur_obs_b
        return self.positions.copy(), self.rotations.copy()


def build_odometry(
    exp_config,
    batch_size: int,
    device: Union[str, torch.device],
    action_dict: Optional[Dict[int, str]] = None,
) -> BaseOdometry:
    """Factory that builds online odometry estimator from exp_config.odometry.mode."""
    odom_cfg = getattr(exp_config, "odometry", None)
    mode = str(getattr(odom_cfg, "mode", "action")).lower()
    init_from_gt = bool(getattr(odom_cfg, "init_from_gt", True))

    possible_actions = list(exp_config.TASK_CONFIG.TASK.POSSIBLE_ACTIONS)
    has_stop = "STOP" in possible_actions

    if mode == "gt":
        return GroundTruthOdometry(
            batch_size=batch_size,
            init_from_gt=True,
            has_stop=has_stop,
            action_dict=action_dict,
        )
    if mode == "action":
        sim_cfg = exp_config.TASK_CONFIG.SIMULATOR
        return ActionIntegrationOdometry(
            batch_size=batch_size,
            forward_step_size=float(sim_cfg.FORWARD_STEP_SIZE),
            turn_angle_deg=float(sim_cfg.TURN_ANGLE),
            init_from_gt=init_from_gt,
            has_stop=has_stop,
            action_dict=action_dict,
        )
    if mode == "vo":
        sim_cfg = exp_config.TASK_CONFIG.SIMULATOR
        vo_cfg = odom_cfg.vo
        pretrained_ckpts = {
            "forward": str(vo_cfg.ckpt_forward),
            "left": str(vo_cfg.ckpt_left),
            "right": str(vo_cfg.ckpt_right),
            "all": str(vo_cfg.ckpt_all),
        }
        vo_dropin = PointNavVODropIn(
            device=device,
            model_name=str(vo_cfg.model_name),
            visual_backbone=str(vo_cfg.visual_backbone),
            visual_type=list(vo_cfg.visual_type),
            hidden_size=int(vo_cfg.hidden_size),
            dropout_p=float(vo_cfg.dropout_p),
            discretize_depth=str(vo_cfg.discretize_depth),
            discretized_depth_channels=int(vo_cfg.discretized_depth_channels),
            regress_type=str(vo_cfg.regress_type),
            mode=str(vo_cfg.mode),
            rnd_mode_n=int(vo_cfg.rnd_mode_n),
            obs_transform=str(vo_cfg.obs_transform),
            vis_size_w=int(vo_cfg.vis_size_w),
            vis_size_h=int(vo_cfg.vis_size_h),
            min_depth=float(sim_cfg.DEPTH_SENSOR.MIN_DEPTH),
            max_depth=float(sim_cfg.DEPTH_SENSOR.MAX_DEPTH),
            hfov=float(sim_cfg.DEPTH_SENSOR.HFOV),
            pretrained=bool(vo_cfg.pretrained),
            pretrained_ckpts=pretrained_ckpts,
        )
        return VisualOdometryEstimator(
            batch_size=batch_size,
            vo_module=vo_dropin,
            init_from_gt=init_from_gt,
            has_stop=has_stop,
            action_dict=action_dict,
        )

    raise ValueError(f"Unsupported odometry.mode '{mode}'. Expected one of ['gt', 'action', 'vo'].")
