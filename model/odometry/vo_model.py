"""Minimal drop-in Visual Odometry (F_o) module ported from ICCV 2021 PointNav-VO:
"The Surprising Effectiveness of Visual Odometry Techniques for Embodied PointGoal Navigation"
https://github.com/Xiaoming-Zhao/PointNav-VO

Self-contained implementation reusing this repo's ResNet and RunningMeanAndVar
without requiring PointNav-VO's separate Habitat environment.
"""

from collections import OrderedDict
import numbers
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.resnet import resnet as local_resnet
from model.resnet.running_mean_and_var import RunningMeanAndVar


# Action constants matching PointNav-VO checkpoints (model_states indexing)
UNIFIED = -1
STOP = 0
MOVE_FORWARD = 1
TURN_LEFT = 2
TURN_RIGHT = 3

N_ACTS = 4
EMBED_DIM = 32
RGB_PAIR_CHANNEL = 6
DEPTH_PAIR_CHANNEL = 2
TOP_DOWN_VIEW_PAIR_CHANNEL = 2
DEFAULT_DELTA_STATE_SIZE = 3

ACT_IDX2NAME = {
    MOVE_FORWARD: "forward",
    TURN_LEFT: "left",
    TURN_RIGHT: "right",
}
ACT_NAME2IDX = {
    "forward": MOVE_FORWARD,
    "left": TURN_LEFT,
    "right": TURN_RIGHT,
    "all": UNIFIED,
}


def _get_resnet_backbone(backbone_name: str):
    if hasattr(local_resnet, backbone_name):
        return getattr(local_resnet, backbone_name)
    if backbone_name == "resnet101":
        def _resnet101(in_channels, base_planes, ngroups):
            return local_resnet.ResNet(
                in_channels, base_planes, ngroups, local_resnet.Bottleneck, [3, 4, 23, 3]
            )
        return _resnet101
    raise ValueError(f"Unsupported VO ResNet backbone: {backbone_name}")


class Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.contiguous().view(x.size(0), -1).contiguous()


def _image_resize_shortest_edge(
    img: torch.Tensor, size: int, channels_last: bool = False
) -> torch.Tensor:
    no_batch_dim = len(img.shape) == 3
    if no_batch_dim:
        img = img.unsqueeze(0)
    if channels_last:
        h, w = img.shape[-3:-1]
        img = img.permute(0, 3, 1, 2).contiguous()
    else:
        h, w = img.shape[-2:]

    scale = size / min(h, w)
    new_h = int(h * scale)
    new_w = int(w * scale)
    img = F.interpolate(img.float(), size=(new_h, new_w), mode="area").to(dtype=img.dtype)

    if channels_last:
        img = img.permute(0, 2, 3, 1).contiguous()
    if no_batch_dim:
        img = img.squeeze(0)
    return img


def _center_crop(img: torch.Tensor, size: Tuple[int, int], channels_last: bool = False) -> torch.Tensor:
    if channels_last:
        h, w = img.shape[-3:-1]
    else:
        h, w = img.shape[-2:]
    cropx, cropy = size
    startx = max(0, w // 2 - (cropx // 2))
    starty = max(0, h // 2 - (cropy // 2))
    if channels_last:
        return img[..., starty : starty + cropy, startx : startx + cropx, :]
    return img[..., starty : starty + cropy, startx : startx + cropx]


class ResizeCenterCropper(nn.Module):
    def __init__(self, size: Union[int, Tuple[int, int]], channels_last: bool = False):
        super().__init__()
        if isinstance(size, numbers.Number):
            size = (int(size), int(size))
        assert len(size) == 2, "size must be (w, h)"
        self._size = (int(size[0]), int(size[1]))
        self.channels_last = channels_last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _center_crop(
            _image_resize_shortest_edge(x, max(self._size), channels_last=self.channels_last),
            self._size,
            channels_last=self.channels_last,
        )


class Resizer(nn.Module):
    def __init__(self, size: Union[int, Tuple[int, int]], channels_last: bool = False):
        super().__init__()
        if isinstance(size, numbers.Number):
            size = (int(size), int(size))
        assert len(size) == 2, "size must be (w, h)"
        self._size = (int(size[0]), int(size[1]))
        self.channels_last = channels_last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _image_resize_shortest_edge(
            x, min(self._size), channels_last=self.channels_last
        )


class NormalizedDepth2TopDownViewTorch:
    """Port of PointNav-VO's NormalizedDepth2TopDownViewHabitatTorch.

    Projects normalized depth [H, W, 1] in [0, 1] into a single-channel ego-centric
    top-down density map [H, W, 1] in [0, 1].
    """

    def __init__(
        self,
        min_depth: float,
        max_depth: float,
        vis_size_h: int,
        vis_size_w: int,
        hfov: float,
        ksize: int = 3,
        rows_around_center: int = 50,
        flag_center_crop: bool = True,
    ):
        self._epsilon = 0.01
        self._min_depth = float(min_depth)
        self._max_depth = float(max_depth)
        self._vis_size_h = int(vis_size_h)
        self._vis_size_w = int(vis_size_w)
        # Accept either degrees (> 2*pi) or radians (<= 2*pi)
        hfov_val = float(hfov)
        self._hfov_rad = float(np.deg2rad(hfov_val)) if hfov_val > 2.0 * np.pi else hfov_val
        self._ksize = int(ksize)
        self._rows_around_center = int(rows_around_center)
        self._flag_center_crop = bool(flag_center_crop)

        u0 = self._vis_size_w / 2.0
        v0 = self._vis_size_h / 2.0
        f = (self._vis_size_w / 2.0) / np.tan(self._hfov_rad / 2.0)
        self._K = torch.tensor(
            [[f, 0.0, u0], [0.0, f, v0], [0.0, 0.0, 1.0]], dtype=torch.float32
        )
        self._K_inv = torch.inverse(self._K)

    def _get_true_depth(self, depth: torch.Tensor) -> torch.Tensor:
        return depth * (self._max_depth - self._min_depth) + self._min_depth

    def _get_x_range(self, depth: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        homo_coords_2d = torch.tensor(
            [[self._vis_size_w - 0.5], [0.0], [1.0]], dtype=torch.float32
        )
        coords_3d = torch.matmul(self._K_inv, homo_coords_2d) * depth
        coords_3d = coords_3d.to(device)
        return -coords_3d[0], coords_3d[0]

    @staticmethod
    def _remove_depth_zero_border(
        depth: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        nonzero = torch.nonzero(depth[:, :, 0] > 0, as_tuple=False)
        if nonzero.numel() == 0:
            return depth[:0, :0, 0], (0, 0, 0, 0)
        min_row = int(nonzero[:, 0].min().item())
        max_row = int(nonzero[:, 0].max().item())
        min_col = int(nonzero[:, 1].min().item())
        max_col = int(nonzero[:, 1].max().item())
        return (
            depth[min_row : (max_row + 1), min_col : (max_col + 1), 0],
            (min_row, max_row, min_col, max_col),
        )

    def _compute_coords_3d(self, depth: torch.Tensor, min_nonzero_col: int) -> torch.Tensor:
        if self._flag_center_crop:
            center_row = int(np.ceil(depth.shape[0] / 2.0))
            min_row = max(0, center_row - self._rows_around_center)
            max_row = min(depth.shape[0], center_row + self._rows_around_center)
        else:
            min_row = 0
            max_row = min(self._rows_around_center * 2, depth.shape[0])

        valid_rows = max_row - min_row
        v_coords, u_coords = torch.meshgrid(
            torch.arange(valid_rows, device=depth.device),
            torch.arange(depth.shape[1], device=depth.device),
            indexing="ij",
        )
        v_coords = v_coords.reshape(-1).float() + 0.5
        u_coords = u_coords.reshape(-1).float() + float(min_nonzero_col) + 0.5

        homo_coords_2d = torch.stack(
            [u_coords, v_coords, torch.ones_like(u_coords)], dim=0
        )
        coords_3d = torch.matmul(self._K_inv.to(depth.device), homo_coords_2d)
        true_depth = self._get_true_depth(depth[min_row:max_row, :]).reshape(-1)
        coords_3d = coords_3d * true_depth
        # [right, forward, up]
        coords_3d = coords_3d[[0, 2, 1], :]
        return coords_3d

    def _compute_pixel_coords(self, coords_2d: torch.Tensor) -> torch.Tensor:
        min_x, max_x = self._get_x_range(self._max_depth, device=coords_2d.device)
        x_range = max_x - min_x

        ndc = coords_2d.clone()
        ndc[0, :] = (ndc[0, :] - min_x) / (x_range * (1.0 + self._epsilon))
        ndc[1, :] = (ndc[1, :] - self._min_depth) / (
            (self._max_depth - self._min_depth) * (1.0 + self._epsilon)
        )

        pixel_coords = ndc[[1, 0], :]
        pixel_coords[0, :] = self._vis_size_h - torch.ceil(
            self._vis_size_h * pixel_coords[0, :]
        )
        pixel_coords[1, :] = torch.floor(self._vis_size_w * pixel_coords[1, :])
        return pixel_coords.long()

    def _cnt_points_in_pixel(self, coords_2d: torch.Tensor) -> torch.Tensor:
        pixel_coords = self._compute_pixel_coords(coords_2d)
        unique_pixel_coords, unique_cnt = torch.unique(
            pixel_coords, dim=1, sorted=False, return_counts=True
        )
        top_down_cnt = torch.zeros(
            (self._vis_size_h, self._vis_size_w), device=coords_2d.device
        )
        valid_flags = (
            (unique_pixel_coords[0, :] >= 0)
            & (unique_pixel_coords[0, :] < self._vis_size_h)
            & (unique_pixel_coords[1, :] >= 0)
            & (unique_pixel_coords[1, :] < self._vis_size_w)
        )
        top_down_cnt[
            unique_pixel_coords[0, valid_flags], unique_pixel_coords[1, valid_flags]
        ] = unique_cnt.float()[valid_flags]
        return top_down_cnt

    def gen_top_down_view(self, normalized_depth: torch.Tensor) -> torch.Tensor:
        depth_no_zero_border, depth_nonzero_infos = self._remove_depth_zero_border(
            normalized_depth
        )
        if depth_no_zero_border.numel() == 0:
            return torch.zeros(
                (self._vis_size_h, self._vis_size_w, 1), device=normalized_depth.device
            )

        blurred = cv2.GaussianBlur(
            depth_no_zero_border.detach().cpu().numpy().astype(np.float32),
            (self._ksize, self._ksize),
            sigmaX=0,
            sigmaY=0,
            borderType=cv2.BORDER_ISOLATED,
        )
        new_depth = torch.from_numpy(blurred).to(
            device=normalized_depth.device, dtype=torch.float32
        )
        coords_3d = self._compute_coords_3d(new_depth, depth_nonzero_infos[2])
        top_down_cnt = self._cnt_points_in_pixel(coords_3d[:2, :])

        cnt_bound = torch.max(top_down_cnt)
        if cnt_bound <= 0:
            top_down_view = torch.zeros(
                (self._vis_size_h, self._vis_size_w), device=normalized_depth.device
            )
        else:
            top_down_view = torch.clamp(top_down_cnt / cnt_bound, max=1.0)
        return top_down_view.unsqueeze(-1)


class VOResNetEncoder(nn.Module):
    """Exact port of PointNav-VO's paired-observation ResNetEncoder."""

    def __init__(
        self,
        *,
        observation_space: Sequence[str],
        observation_size: Tuple[int, int],
        baseplanes: int = 32,
        ngroups: int = 32,
        make_backbone=None,
        normalize_visual_inputs: bool = False,
        after_compression_flat_size: int = 2048,
        rgb_pair_channel: int = RGB_PAIR_CHANNEL,
        depth_pair_channel: int = DEPTH_PAIR_CHANNEL,
        discretized_depth_channels: int = 0,
        top_down_view_pair_channel: int = TOP_DOWN_VIEW_PAIR_CHANNEL,
    ):
        super().__init__()
        spatial_size_w, spatial_size_h = observation_size

        self._n_input_rgb = rgb_pair_channel if "rgb" in observation_space else 0
        self._n_input_depth = depth_pair_channel if "depth" in observation_space else 0
        self._n_input_discretized_depth = (
            discretized_depth_channels * 2 if "discretized_depth" in observation_space else 0
        )
        self._n_input_top_down_view = (
            top_down_view_pair_channel if "top_down_view" in observation_space else 0
        )

        input_channels = (
            self._n_input_depth
            + self._n_input_rgb
            + self._n_input_discretized_depth
            + self._n_input_top_down_view
        )
        assert input_channels > 0, "VO model must have at least one visual modality."

        if normalize_visual_inputs:
            self.running_mean_and_var = RunningMeanAndVar(input_channels)
        else:
            self.running_mean_and_var = nn.Sequential()

        self.backbone = make_backbone(input_channels, baseplanes, ngroups)
        final_spatial_w = int(
            np.ceil(spatial_size_w * self.backbone.final_spatial_compress)
        )
        final_spatial_h = int(
            np.ceil(spatial_size_h * self.backbone.final_spatial_compress)
        )
        num_compression_channels = int(
            round(after_compression_flat_size / (final_spatial_w * final_spatial_h))
        )
        self.compression = nn.Sequential(
            nn.Conv2d(
                self.backbone.final_channels,
                num_compression_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(1, num_compression_channels),
            nn.ReLU(True),
        )
        self.output_shape = (
            num_compression_channels,
            final_spatial_h,
            final_spatial_w,
        )

    def forward(self, observation_pairs: Dict[str, torch.Tensor]) -> torch.Tensor:
        cnn_input = []

        if self._n_input_rgb > 0:
            rgb_obs = observation_pairs["rgb"].permute(0, 3, 1, 2) / 255.0
            half = self._n_input_rgb // 2
            cnn_input.append([rgb_obs[:, :half, :], rgb_obs[:, half:, :]])

        if self._n_input_depth > 0:
            depth_obs = observation_pairs["depth"].permute(0, 3, 1, 2)
            half = self._n_input_depth // 2
            cnn_input.append([depth_obs[:, :half, :], depth_obs[:, half:, :]])

        if self._n_input_discretized_depth > 0:
            dd_obs = observation_pairs["discretized_depth"].permute(0, 3, 1, 2)
            half = self._n_input_discretized_depth // 2
            cnn_input.append([dd_obs[:, :half, :], dd_obs[:, half:, :]])

        if self._n_input_top_down_view > 0:
            td_obs = observation_pairs["top_down_view"].permute(0, 3, 1, 2)
            half = self._n_input_top_down_view // 2
            cnn_input.append([td_obs[:, :half, :], td_obs[:, half:, :]])

        # Order matches PointNav-VO:
        # [prev_rgb, prev_depth, prev_dd, prev_td, cur_rgb, cur_depth, cur_dd, cur_td]
        interleaved = [item for group in zip(*cnn_input) for item in group]
        x = torch.cat(interleaved, dim=1)
        x = self.running_mean_and_var(x)
        x = self.backbone(x)
        x = self.compression(x)
        return x


class VisualOdometryCNNBase(nn.Module):
    def __init__(
        self,
        *,
        observation_space: Sequence[str],
        observation_size: Tuple[int, int],
        hidden_size: int = 512,
        resnet_baseplanes: int = 32,
        backbone: str = "resnet18",
        normalize_visual_inputs: bool = True,
        output_dim: int = DEFAULT_DELTA_STATE_SIZE,
        dropout_p: float = 0.2,
        after_compression_flat_size: int = 2048,
        rgb_pair_channel: int = RGB_PAIR_CHANNEL,
        depth_pair_channel: int = DEPTH_PAIR_CHANNEL,
        discretized_depth_channels: int = 0,
        top_down_view_pair_channel: int = TOP_DOWN_VIEW_PAIR_CHANNEL,
    ):
        super().__init__()
        self.visual_encoder = VOResNetEncoder(
            observation_space=observation_space,
            observation_size=observation_size,
            baseplanes=resnet_baseplanes,
            ngroups=resnet_baseplanes // 2,
            make_backbone=_get_resnet_backbone(backbone),
            normalize_visual_inputs=normalize_visual_inputs,
            after_compression_flat_size=after_compression_flat_size,
            rgb_pair_channel=rgb_pair_channel,
            depth_pair_channel=depth_pair_channel,
            discretized_depth_channels=discretized_depth_channels,
            top_down_view_pair_channel=top_down_view_pair_channel,
        )
        self.visual_fc = nn.Sequential(
            Flatten(),
            nn.Dropout(dropout_p),
            nn.Linear(int(np.prod(self.visual_encoder.output_shape)), hidden_size),
            nn.ReLU(True),
        )
        self.output_head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(hidden_size, output_dim),
        )
        nn.init.orthogonal_(self.output_head[1].weight)
        nn.init.constant_(self.output_head[1].bias, 0)

    def forward(self, observation_pairs: Dict[str, torch.Tensor]) -> torch.Tensor:
        feats = self.visual_encoder(observation_pairs)
        feats = self.visual_fc(feats)
        return self.output_head(feats)


class VisualOdometryCNNActEmbed(nn.Module):
    def __init__(
        self,
        *,
        observation_space: Sequence[str],
        observation_size: Tuple[int, int],
        hidden_size: int = 512,
        resnet_baseplanes: int = 32,
        backbone: str = "resnet18",
        normalize_visual_inputs: bool = True,
        output_dim: int = DEFAULT_DELTA_STATE_SIZE,
        dropout_p: float = 0.2,
        discretized_depth_channels: int = 0,
        after_compression_flat_size: int = 2048,
        n_acts: int = N_ACTS,
    ):
        super().__init__()
        self.action_embedding = nn.Embedding(n_acts + 1, EMBED_DIM)
        self.visual_encoder = VOResNetEncoder(
            observation_space=observation_space,
            observation_size=observation_size,
            baseplanes=resnet_baseplanes,
            ngroups=resnet_baseplanes // 2,
            make_backbone=_get_resnet_backbone(backbone),
            normalize_visual_inputs=normalize_visual_inputs,
            discretized_depth_channels=discretized_depth_channels,
            after_compression_flat_size=after_compression_flat_size,
        )
        self.flatten = Flatten()
        self.hidden_generator = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(int(np.prod(self.visual_encoder.output_shape)) + EMBED_DIM, hidden_size),
            nn.ReLU(True),
        )
        self.output_head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(hidden_size, output_dim),
        )
        nn.init.orthogonal_(self.output_head[1].weight)
        nn.init.constant_(self.output_head[1].bias, 0)

    def forward(
        self, observation_pairs: Dict[str, torch.Tensor], actions: torch.Tensor
    ) -> torch.Tensor:
        act_embed = self.action_embedding(actions)
        visual_feats = self.flatten(self.visual_encoder(observation_pairs))
        hidden = self.hidden_generator(torch.cat((visual_feats, act_embed), dim=1))
        return self.output_head(hidden)


def build_vo_cnn_model(
    model_name: str,
    *,
    observation_space: Sequence[str],
    observation_size: Tuple[int, int],
    hidden_size: int = 512,
    backbone: str = "resnet18",
    normalize_visual_inputs: bool = True,
    output_dim: int = DEFAULT_DELTA_STATE_SIZE,
    dropout_p: float = 0.2,
    discretized_depth_channels: int = 10,
) -> nn.Module:
    """Build any PointNav-VO CNN variant by its official registry name."""
    resnet_baseplanes = 64 if "wider" in model_name else 32
    dd_channels = (
        discretized_depth_channels
        if ("discretize_depth" in model_name or "_dd" in model_name)
        else 0
    )

    if model_name in ("vo_cnn_act_embed", "vo_cnn_wider_act_embed"):
        return VisualOdometryCNNActEmbed(
            observation_space=observation_space,
            observation_size=observation_size,
            hidden_size=hidden_size,
            resnet_baseplanes=resnet_baseplanes,
            backbone=backbone,
            normalize_visual_inputs=normalize_visual_inputs,
            output_dim=output_dim,
            dropout_p=dropout_p,
            discretized_depth_channels=dd_channels,
        )

    valid_names = {
        "vo_cnn",
        "vo_cnn_rgb",
        "vo_cnn_wider",
        "vo_cnn_deeper",
        "vo_cnn_rgb_d_dd",
        "vo_cnn_rgb_d_top_down",
        "vo_cnn_rgb_dd_top_down",
        "vo_cnn_d_dd_top_down",
        "vo_cnn_rgb_d_dd_top_down",
        "vo_cnn_discretize_depth_top_down",
    }
    if model_name not in valid_names:
        raise ValueError(f"Unsupported VO model_name '{model_name}'. Expected one of {sorted(valid_names)}")

    return VisualOdometryCNNBase(
        observation_space=observation_space,
        observation_size=observation_size,
        hidden_size=hidden_size,
        resnet_baseplanes=resnet_baseplanes,
        backbone=backbone,
        normalize_visual_inputs=normalize_visual_inputs,
        output_dim=output_dim,
        dropout_p=dropout_p,
        discretized_depth_channels=dd_channels,
    )


class PointNavVODropIn:
    """Minimal drop-in Visual Odometry module mirroring PointNav-VO's
    BaseRLTrainerWithVO._compute_local_delta_states_from_vo.

    Usage:
        delta = vo.compute_local_delta_states_from_vo(prev_obs, cur_obs, action)
        # delta = [dx, dz, dyaw] in agent's local frame at t (meters, meters, radians)
    """

    def __init__(
        self,
        *,
        device: Union[str, torch.device] = "cuda:0",
        model_name: str = "vo_cnn_rgb_d_dd_top_down",
        visual_backbone: str = "resnet18",
        visual_type: Sequence[str] = ("rgb", "depth", "discretized_depth", "top_down_view"),
        hidden_size: int = 512,
        dropout_p: float = 0.2,
        discretize_depth: str = "hard",
        discretized_depth_channels: int = 10,
        regress_type: str = "sep_act",
        mode: str = "det",
        rnd_mode_n: int = 10,
        obs_transform: str = "none",
        vis_size_w: int = 341,
        vis_size_h: int = 192,
        min_depth: float = 0.0,
        max_depth: float = 10.0,
        hfov: float = 90.0,
        pretrained: bool = True,
        pretrained_ckpts: Optional[Dict[str, str]] = None,
    ):
        self.device = torch.device(device)
        self.model_name = model_name
        self.visual_type = list(visual_type)
        self.discretize_depth = discretize_depth
        self.discretized_depth_channels = int(discretized_depth_channels)
        self.regress_type = regress_type
        self.mode = mode
        self.rnd_mode_n = int(rnd_mode_n)
        self.vis_size_w = int(vis_size_w)
        self.vis_size_h = int(vis_size_h)

        if obs_transform == "resize_crop":
            self._obs_transformer = ResizeCenterCropper(size=(self.vis_size_w, self.vis_size_h))
        elif obs_transform == "resize":
            self._obs_transformer = Resizer(size=(self.vis_size_w, self.vis_size_h))
        else:
            self._obs_transformer = None

        self._use_discretized_depth = (
            "discretized_depth" in self.visual_type
            or "discretize_depth" in self.model_name
            or "_dd" in self.model_name
        )
        self._use_top_down = (
            "top_down_view" in self.visual_type or "top_down" in self.model_name
        )

        if self._use_discretized_depth:
            if self.discretize_depth != "hard":
                raise NotImplementedError(f"Unsupported discretize_depth: {self.discretize_depth}")
            self._discretized_depth_end_vals = [
                i / float(self.discretized_depth_channels)
                for i in range(self.discretized_depth_channels)
            ] + [1.0]

        if self._use_top_down:
            self._top_down_view_generator = NormalizedDepth2TopDownViewTorch(
                min_depth=min_depth,
                max_depth=max_depth,
                vis_size_h=self.vis_size_h,
                vis_size_w=self.vis_size_w,
                hfov=hfov,
            )
        else:
            self._top_down_view_generator = None

        if self.regress_type == "unified_act":
            model_names = ["all"]
        elif self.regress_type == "sep_act":
            model_names = ["forward", "left", "right"]
        else:
            raise ValueError(f"Unsupported regress_type: {self.regress_type}")

        self.vo_models: "OrderedDict[str, nn.Module]" = OrderedDict()
        for k in model_names:
            model = build_vo_cnn_model(
                self.model_name,
                observation_space=self.visual_type,
                observation_size=(self.vis_size_w, self.vis_size_h),
                hidden_size=hidden_size,
                backbone=visual_backbone,
                normalize_visual_inputs=True,
                output_dim=3,
                dropout_p=dropout_p,
                discretized_depth_channels=self.discretized_depth_channels,
            )
            model.to(self.device)
            model.eval()
            self.vo_models[k] = model

        if pretrained:
            pretrained_ckpts = pretrained_ckpts or {}
            self._load_pretrained_weights(model_names, pretrained_ckpts)

    def _load_pretrained_weights(
        self, model_names: Sequence[str], pretrained_ckpts: Dict[str, str]
    ) -> None:
        loaded_files: Dict[str, dict] = {}
        for k in model_names:
            ckpt_path = pretrained_ckpts.get(k, "")
            if not ckpt_path or not os.path.isfile(ckpt_path):
                raise FileNotFoundError(
                    f"PointNav-VO pretrained checkpoint for action '{k}' not found at '{ckpt_path}'. "
                    f"Download PointNav-VO weights (e.g. act_forward.pth / act_left_right_inv_joint.pth) "
                    f"and set odometry.vo.ckpt_{k}, or set odometry.vo.pretrained=False."
                )
            if ckpt_path not in loaded_files:
                loaded_files[ckpt_path] = torch.load(ckpt_path, map_location=self.device)
            ckpt = loaded_files[ckpt_path]

            if "model_state" in ckpt:
                state_dict = ckpt["model_state"]
            elif "model_states" in ckpt:
                act_idx = ACT_NAME2IDX[k]
                if act_idx in ckpt["model_states"]:
                    state_dict = ckpt["model_states"][act_idx]
                elif str(act_idx) in ckpt["model_states"]:
                    state_dict = ckpt["model_states"][str(act_idx)]
                elif k in ckpt["model_states"]:
                    state_dict = ckpt["model_states"][k]
                else:
                    raise KeyError(
                        f"Checkpoint '{ckpt_path}' model_states missing key {act_idx} / '{k}'."
                    )
            elif "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            else:
                state_dict = ckpt

            self.vo_models[k].load_state_dict(state_dict)
            self.vo_models[k].eval()

    def _discretize_depth_func(self, raw_depth: torch.Tensor) -> torch.Tensor:
        depth = torch.clamp(raw_depth, 0.0, 1.0)
        c = self.discretized_depth_channels
        discretized = torch.zeros((*depth.shape, c), device=depth.device, dtype=torch.float32)
        for i in range(c):
            lo = self._discretized_depth_end_vals[i]
            hi = self._discretized_depth_end_vals[i + 1]
            if i == c - 1:
                mask = (depth >= lo) & (depth <= hi)
            else:
                mask = (depth >= lo) & (depth < hi)
            discretized[..., i] = mask.float()
        return discretized

    @staticmethod
    def _extract_frame(obs: Dict, primary_key: str, fallback_key: str) -> torch.Tensor:
        val = obs[primary_key] if primary_key in obs else obs[fallback_key]
        if isinstance(val, torch.Tensor):
            t = val.detach().float()
        else:
            t = torch.as_tensor(val, dtype=torch.float32)
        if t.dim() == 4 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.dim() == 2:
            t = t.unsqueeze(-1)
        return t

    def _resize_to_target(
        self, rgb_pair: torch.Tensor, depth_pair: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._obs_transformer is not None:
            tmp = torch.cat((rgb_pair, depth_pair), dim=3)
            if not self._obs_transformer.channels_last:
                tmp = tmp.permute(0, 3, 1, 2)
            tmp = self._obs_transformer(tmp)
            if not self._obs_transformer.channels_last:
                tmp = tmp.permute(0, 2, 3, 1)
            rgb_pair = tmp[:, :, :, :6]
            depth_pair = tmp[:, :, :, 6:]

        cur_h, cur_w = rgb_pair.shape[1], rgb_pair.shape[2]
        if cur_h != self.vis_size_h or cur_w != self.vis_size_w:
            rgb_pair = F.interpolate(
                rgb_pair.permute(0, 3, 1, 2),
                size=(self.vis_size_h, self.vis_size_w),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            depth_pair = F.interpolate(
                depth_pair.permute(0, 3, 1, 2),
                size=(self.vis_size_h, self.vis_size_w),
                mode="nearest",
            ).permute(0, 2, 3, 1)
            depth_pair = torch.clamp(depth_pair, 0.0, 1.0)
        return rgb_pair, depth_pair

    def compute_local_delta_states_from_vo(
        self,
        prev_obs: Dict,
        cur_obs: Dict,
        action: Union[int, str],
    ) -> np.ndarray:
        """Predict local relative motion [dx, dz, dyaw] from (prev_obs, cur_obs, action).

        Args:
            prev_obs: dict containing 'rgb' (or 'panoramic_rgb') in [0, 255] and
                'depth' (or 'panoramic_depth') in [0, 1].
            cur_obs: same format for current step.
            action: PointNav-VO action index (0=stop, 1=forward, 2=left, 3=right)
                or canonical action name ('stop', 'forward', 'left', 'right').

        Returns:
            np.ndarray of shape (3,) float32: [dx, dz, dyaw] in agent local frame
            (meters, meters, radians).
        """
        if isinstance(action, str):
            act_name = action.lower()
            if act_name == "stop":
                return np.zeros(3, dtype=np.float32)
            act_idx = ACT_NAME2IDX[act_name]
        else:
            act_idx = int(action)
            if act_idx == STOP:
                return np.zeros(3, dtype=np.float32)
            act_name = ACT_IDX2NAME[act_idx]

        prev_rgb = self._extract_frame(prev_obs, "rgb", "panoramic_rgb").to(self.device)
        cur_rgb = self._extract_frame(cur_obs, "rgb", "panoramic_rgb").to(self.device)
        rgb_pair = torch.cat([prev_rgb, cur_rgb], dim=2).unsqueeze(0)

        prev_depth = self._extract_frame(prev_obs, "depth", "panoramic_depth").to(self.device)
        cur_depth = self._extract_frame(cur_obs, "depth", "panoramic_depth").to(self.device)
        depth_pair = torch.cat([prev_depth, cur_depth], dim=2).unsqueeze(0)

        rgb_pair, depth_pair = self._resize_to_target(rgb_pair, depth_pair)
        obs_pairs: Dict[str, torch.Tensor] = {"rgb": rgb_pair, "depth": depth_pair}

        if self._use_discretized_depth:
            prev_dd = self._discretize_depth_func(depth_pair[0, :, :, 0])
            cur_dd = self._discretize_depth_func(depth_pair[0, :, :, 1])
            obs_pairs["discretized_depth"] = torch.cat((prev_dd, cur_dd), dim=2).unsqueeze(0)

        if self._use_top_down and self._top_down_view_generator is not None:
            prev_td = self._top_down_view_generator.gen_top_down_view(
                depth_pair[0, :, :, 0].unsqueeze(-1)
            )
            cur_td = self._top_down_view_generator.gen_top_down_view(
                depth_pair[0, :, :, 1].unsqueeze(-1)
            )
            obs_pairs["top_down_view"] = torch.cat((prev_td, cur_td), dim=2).unsqueeze(0)

        model_key = "all" if self.regress_type == "unified_act" else act_name
        model = self.vo_models[model_key]

        with torch.no_grad():
            if self.mode == "det":
                model.eval()
                if "act_embed" in self.model_name:
                    act_tensor = torch.tensor([act_idx], dtype=torch.long, device=self.device)
                    deltas = model(obs_pairs, act_tensor)
                else:
                    deltas = model(obs_pairs)
                return deltas[0].detach().cpu().numpy().astype(np.float32)
            elif self.mode == "rnd":
                model.train()
                preds = []
                act_tensor = (
                    torch.tensor([act_idx], dtype=torch.long, device=self.device)
                    if "act_embed" in self.model_name
                    else None
                )
                for _ in range(self.rnd_mode_n):
                    d = model(obs_pairs, act_tensor) if act_tensor is not None else model(obs_pairs)
                    preds.append(d[0].detach().cpu().numpy())
                model.eval()
                return np.mean(np.stack(preds, axis=0), axis=0).astype(np.float32)
            else:
                raise ValueError(f"Unsupported VO inference mode: {self.mode}")
