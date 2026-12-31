import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from util import *
from torch.optim import Adam
import random
from random import choice
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
#from trainer import writeSummary
from copy import deepcopy
try:
    from torch.utils.tensorboard import SummaryWriter
except:
    pass
from time import time
import math
import nerfacc

from ngp import NGPRadianceField
from utils2 import Rays

from utils2 import (
    MIPNERF360_UNBOUNDED_SCENES,
    NERF_SYNTHETIC_SCENES,
    render_image_with_occgrid,
    render_image_with_occgrid_test,
    set_random_seed,
)
from nerfacc.estimators.occ_grid import OccGridEstimator
# torch.manual_seed(144152)
# torch.cuda.manual_seed_all(144152)
# np.random.seed(144152)
# random.seed(144152)
"""H=144
W=192
hfov=np.pi*(2/3)
focal_x=0.5*W/(np.tan(hfov/2))
focal_y= 0.5*H/(np.tan(hfov/2))
K=np.array([
    [focal_x,0,0.5*W],
    [0,focal_y,0.5*H],
    [0,0,1]
])"""
"""def Quat2Rotation(x,y,z,w):
    l1 = torch.stack([1 - 2 * y ** 2 - 2 * z ** 2, 2 * x * y + 2 * w * z, 2 * x * z - 2 * w * y],dim=0)
    l2 = torch.stack([2 * x * y - 2 * w * z, 1 - 2 * x ** 2 - 2 * z ** 2, 2 * y * z + 2 * w * x],dim=0)
    l3 = torch.stack([2 * x * z + 2 * w * y, 2 * y * z - 2 * w * x, 1 - 2 * x ** 2 - 2 * y ** 2], dim=0)
    T_w = torch.stack([l1,l2,l3],dim=0)
    return T_w

def Rotation2Quat(pose):
    m11,m22,m33 = pose[0][0],pose[1][1],pose[2][2]
    m12,m13,m21,m23,m31,m32 = pose[0][1],pose[0][2],pose[1][0],pose[1][2],pose[2][0],pose[2][1]
    x,y,z,w = torch.sqrt(m11-m22-m33+1)/2,torch.sqrt(-m11+m22-m33+1)/2,torch.sqrt(-m11-m22+m33+1)/2,torch.sqrt(m11+m22+m33+1)/2
    Quat_ = torch.tensor([
        [x,(m12+m21)/(4*x),(m13+m31)/(4*x),(m23-m32)/(4*x)],
        [(m12+m21)/(4*y),y,(m23+m32)/(4*y),(m31-m13)/(4*y)],
        [(m13 + m31) / (4 * z), (m23 + m32) / (4 * z), z,(m12 - m21) / (4 * z)],
        [(m23 - m32) / (4 * w), (m31 - m13) / (4 * w), (m12 - m21) / (4 * w),w]
    ], dtype=torch.float32)
    _,index = torch.tensor([x,y,z,w]).max(dim=0)
    Quat = Quat_[index.item()]
    return Quat
"""

def iden(x):
    return x

"""class NeRF_pi(nn.Module):
    
    
    def __init__(self, input_dim, W=64, pos_multires=10, dir_multires=4):
        super(NeRF_pi,self).__init__()
        self.input_dim = input_dim * (pos_multires * 2 + 1)
        self.input_dir_dim = input_dim * (dir_multires * 2 + 1)
        self.pos_freq_bands = (2. ** torch.linspace(0., pos_multires - 1, steps=pos_multires)) * math.pi
        self.dir_freq_bands = (2. ** torch.linspace(0., dir_multires - 1, steps=dir_multires)) * math.pi
        # self.pos_embed_fn = self.embed(pos_freq_bands)
        # self.dir_embed_fn = self.embed(dir_freq_bands)
        # self.input_dim = 50
        self.W = W
        self.part1 = nn.Sequential(
            nn.Linear(self.input_dim, W),
            nn.ReLU(),
            nn.Linear(W, W),
            nn.ReLU(),
            nn.Linear(W, W),
            nn.ReLU()
        )
        self.part2 = nn.Sequential(
            nn.Linear(self.input_dim+W, W),
            nn.ReLU(),
            nn.Linear(W, W),
            nn.ReLU(),
            nn.Linear(W, W),
            nn.ReLU()
        )
        self.part3 = nn.Sequential(
            nn.Linear(W + self.input_dir_dim, W),
            nn.ReLU(),
        )

        self.alpha_linear = nn.Sequential(
            nn.Linear(W, 1),
            nn.ReLU(),
        )
        self.rgb_linear = nn.Sequential(
            nn.Linear(W, 3),
            nn.ReLU()
        )


    # def embed(self,freq_bands):
    #     embed_fns=[iden]
    #     for freq in freq_bands:
    #         for p_fn in [torch.sin, torch.cos]:
    #             def _func(x, p_fn=p_fn, freq=freq):
    #                 return p_fn(x * freq)
    #
    #             embed_fns.append(_func)
    #     return embed_fns
"""
"""    def get_embed(self,x, freq_bands):
        with torch.no_grad():
            x_ = torch.cat([x*freq for freq in freq_bands], -1)
            x_ = torch.cat([fn(x_) for fn in [torch.sin, torch.cos]], -1).float()
            return torch.cat([x, x_], -1).float()


    def forward(self,pts, viewdirs):
        N_ray, N_sample, _ = pts.shape
        viewdirs = viewdirs[:, None].expand(pts.shape).reshape(-1, 3)
        pts = pts.view(-1, 3)
        gamma = self.get_embed(pts, self.pos_freq_bands)
        dirs = self.get_embed(viewdirs, self.dir_freq_bands)
        out = self.part1(gamma)
        out = torch.cat([out, gamma], -1)
        out1 = self.part2(out)
        alpha = self.alpha_linear(out1).view(N_ray, N_sample, -1)
        out2 = self.part3(torch.cat([out1, dirs], -1)).view(N_ray, N_sample, -1)
        rgb = self.rgb_linear(out2).view(N_ray, N_sample, -1)
        return torch.cat([alpha, rgb], dim=2), out2
"""
"""class Prd_Net(nn.Module):
    def __init__(self):
        super(Prd_Net, self).__init__()
        self.atten1 = nn.MultiheadAttention(embed_dim=64, num_heads=1, dropout=0.0, batch_first=True)
        self.atten2 = nn.MultiheadAttention(embed_dim=64, num_heads=1, dropout=0.0, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1, True)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1, True))
        self.fc2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.LeakyReLU(0.1, True),
        )
        self.fc3 = nn.Linear(32, 1)

    def forward(self, prd_map):
        x = F.avg_pool2d(prd_map, (3, 3), 3, 0).view(prd_map.shape[0], prd_map.shape[1], -1).transpose(1, 2)  # [batch, 1200, 64]
        aten1 = self.atten1(x, x, x, need_weights=False)[0]
        aten2 = self.atten2(aten1, aten1, aten1, need_weights=False)[0]  # [batch, 1200, 64]
        fc = self.fc(aten2.mean(dim=1, keepdim=False))  # [batch, 64]
        fc1 = self.fc1(fc)
        fc2 = self.fc2(fc1)
        pred = self.fc3(fc2)
        return fc1, pred
"""
"""class Prd_Net_without_mha(nn.Module):
    def __init__(self):
        super(Prd_Net_without_mha, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1, True)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1, True))
        self.fc2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.LeakyReLU(0.1, True),
        )
        self.fc3 = nn.Linear(32, 1)

    def forward(self, prd_map):
        x = F.avg_pool2d(prd_map, (3, 3), 3, 0).view(prd_map.shape[0], prd_map.shape[1], -1).transpose(1, 2)  # [batch, 1200, 64]
        # aten1 = self.atten1(x, x, x, need_weights=False)[0]
        # aten2 = self.atten2(aten1, aten1, aten1, need_weights=False)[0]  # [batch, 1200, 64]
        fc = self.fc(x.mean(dim=1, keepdim=False))  # [batch, 64]
        fc1 = self.fc1(fc)
        fc2 = self.fc2(fc1)
        pred = self.fc3(fc2)
        return fc1, pred
"""
"""class Prd_Net_without_pred(nn.Module):
    def __init__(self):
        super(Prd_Net_without_pred, self).__init__()
        self.atten1 = nn.MultiheadAttention(embed_dim=64, num_heads=1, dropout=0.0, batch_first=True)
        self.atten2 = nn.MultiheadAttention(embed_dim=64, num_heads=1, dropout=0.0, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1, True)
        )

    def forward(self, prd_map):
        x = F.avg_pool2d(prd_map, (3, 3), 3, 0).view(prd_map.shape[0], prd_map.shape[1], -1).transpose(1, 2)  # [batch, 1200, 64]
        aten1 = self.atten1(x, x, x, need_weights=False)[0]
        aten2 = self.atten2(aten1, aten1, aten1, need_weights=False)[0]  # [batch, 1200, 64]
        fc = self.fc(aten2.mean(dim=1, keepdim=False))  # [batch, 64]
        return fc
"""


"""class Prd_Linear(nn.Module):
    def __init__(self, W):
        super(Prd_Linear, self).__init__()
        self.prd_linear = nn.Sequential(
            nn.Linear(W+3, W),
            nn.ReLU(),
            nn.Linear(W, W),
            nn.ReLU()
        )
        self.f_len = W+3
    def forward(self, x):
        batch_size, H, W, _ = x.shape
        x = x.reshape(-1, self.f_len)
        prd = self.prd_linear(x).view(batch_size, H*W, -1)
        return prd.transpose(1, 2).view(batch_size, 64, H, W)
"""
"""class resnet_block(nn.Module):
    def __init__(self, in_channel, out_channel, alpha = 1):
        super(resnet_block,self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(in_channel),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=alpha, padding=1),
            nn.BatchNorm2d(in_channel),
            nn.LeakyReLU(0.1, True),
        )
        self.byp = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=alpha, padding=1),
            nn.BatchNorm2d(in_channel),
            nn.LeakyReLU(0.1, True),
        )
        self.out = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, True),
        )
    def forward(self,x):
        conv1 = self.conv1(x)
        return self.out(conv1 + self.byp(x))

"""
"""class bypath(nn.Module):
    def __init__(self):
        super(bypath, self).__init__()
        self.front_conv = nn.Sequential(
            resnet_block(4, 64, 2),    # [45, 60]
            resnet_block(64, 128, 2),  # [12, 15]
            resnet_block(128, 256, 2),  # [3, 4]
            nn.Flatten()
        )
        self.out = nn.Sequential(
            nn.Linear(256*12, 1024),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.1, inplace=True),
        )
    def forward(self,x):
        out = self.out(self.front_conv(x))
        return out
"""
"""
class E2E_model(nn.Module):
    def __init__(self, action_space):
        super(E2E_model,self).__init__()
        self.bypath = bypath()
        self.pred_net = Prd_Net()
        self.pred_linear = Prd_Linear(64)
        self.policy_net = nn.Sequential(
            nn.Linear(256+64,256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, action_space)
        )
        self.value_net = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, 1)
        )

    def forward(self, x, type = 'gathering', out_pred=None):  # x:[b, 1, 180, 240]
        if type == 'gathering':
            t0 = time()
            prd_map = self.pred_linear(out_pred)
            fc,pred = self.pred_net(prd_map)
            t1 = time()
            dt1 = t1-t0
            t0 = time()
            out_bypath = self.bypath(x)
            t1 = time()
            dt0 = t1 - t0
            t0 = time()
            pi = self.policy_net(torch.cat([out_bypath, fc], dim=1))
            t1 = time()
            dt_p = t1 - t0
            return F.softmax(pi, dim=1), dt0,dt1,dt_p
        else:
            prd_map = self.pred_linear(out_pred)
            fc, prediction = self.pred_net(prd_map)
            out_bypath = self.bypath(x)
            pi = self.policy_net(torch.cat([out_bypath, fc], dim=1))
            # value = self.value_net(torch.cat([out_bypath, fc], dim=1))
            return F.softmax(pi, dim=1), prediction
"""
"""class E2E_model_without_mha(nn.Module):
    def __init__(self, action_space):
        super(E2E_model_without_mha,self).__init__()
        self.bypath = bypath()
        self.pred_net = Prd_Net_without_mha()
        self.pred_linear = Prd_Linear(64)
        self.policy_net = nn.Sequential(
            nn.Linear(256+64,256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, action_space)
        )
        self.value_net = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, 1)
        )

    def forward(self, x, type = 'gathering', out_pred=None):  # x:[b, 1, 180, 240]
        if type == 'gathering':

            prd_map = self.pred_linear(out_pred)
            fc,pred = self.pred_net(prd_map)

            out_bypath = self.bypath(x)

            pi = self.policy_net(torch.cat([out_bypath, fc], dim=1))
            return F.softmax(pi, dim=1)
        else:
            prd_map = self.pred_linear(out_pred)
            fc, prediction = self.pred_net(prd_map)
            out_bypath = self.bypath(x)
            pi = self.policy_net(torch.cat([out_bypath, fc], dim=1))
            # value = self.value_net(torch.cat([out_bypath, fc], dim=1))
            return F.softmax(pi, dim=1), prediction
"""
"""class E2E_model_without_pred(nn.Module):
    def __init__(self, action_space):
        super(E2E_model_without_pred,self).__init__()
        self.bypath = bypath()
        self.pred_net = Prd_Net_without_pred()
        self.pred_linear = Prd_Linear(64)
        self.policy_net = nn.Sequential(
            nn.Linear(256+64,256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, action_space)
        )
        self.value_net = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1, True),
            nn.Linear(64, 1)
        )

    def forward(self, x, type = 'gathering', out_pred=None):  # x:[b, 1, 180, 240]
        if type == 'gathering':

            prd_map = self.pred_linear(out_pred)
            fc = self.pred_net(prd_map)

            out_bypath = self.bypath(x)
            pi = self.policy_net(torch.cat([out_bypath, fc], dim=1))
            return F.softmax(pi, dim=1)
        else:
            prd_map = self.pred_linear(out_pred)
            fc = self.pred_net(prd_map)
            out_bypath = self.bypath(x)
            pi = self.policy_net(torch.cat([out_bypath, fc], dim=1))
            # value = self.value_net(torch.cat([out_bypath, fc], dim=1))
            return F.softmax(pi, dim=1)
"""
grad_scaler = torch.cuda.amp.GradScaler(2 ** 10)
class NeRF_proc():
    def __init__(self, nerf_tmp, device, nerf_list, estimator, N_sample=192, hfov=90.0):
        super(NeRF_proc,  self).__init__()
        self.nerf = nerf_tmp
        self.feature_t = None
        self.N_sample = N_sample
        self.half_dist = 1.0
        self.jitter = True
        self.device = device
        self.nerf = self.nerf.to(self.device)
        self.nerf_list = nerf_list
        self.estimator=estimator
        self.H=144
        self.W=192
        self.save=0
        self.count=0
        self.data_cache=[]
        self.hfov_deg = float(hfov)
        hfov_rad = np.deg2rad(self.hfov_deg)
        focal = 0.5 * self.W / np.tan(hfov_rad / 2.0)
        self.K = np.array([
            [focal, 0.0, 0.5 * self.W],
            [0.0, focal, 0.5 * self.H],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        #grad_scaler = torch.cuda.amp.GradScaler(2 ** 10)



        self.optimizer = torch.optim.Adam(
                self.nerf.parameters(), lr=6e-3, eps=1e-15, weight_decay=0
            )
        self.scheduler=torch.optim.lr_scheduler.MultiStepLR(self.optimizer,milestones=[1000,2000,3000],gamma=0.33)
        """with open('cameras.txt', 'r') as f:
            K = f.readline()
            K = K.split(' ')
            self.H, self.W = int(K[-2]), int(K[-1])
            self.K = np.array([
                [float(K[0]), 0, float(K[2])],
                [0, float(K[1]), float(K[3])],
                [0, 0, 1]
            ], dtype=np.float32)"""

    def change_target(self,rgb_t):
        with torch.no_grad():
            self.feature_t = rgb_t[0:-1:2, 0:-1:2, :]

    def memory_process(self,rgb_raw,depth, pose, queue, nerf_batch=10800, other_device=None):
        # t0=time()
        # rgb [1,144,192,3]  depth [1,144,192,1]
        #depth, rgb = drgb[:, 0:1], drgb[0, 1:, 0:-1:2, 0:-1:2].transpose(0, 1).transpose(1, 2)##dep [1,1,180,240]   rgb [90,120，3]
        rgb=rgb_raw[0,0:-1:2,0:-1:2,:]  #[72,96,3]     depth [1,144,192,1]

        depths, z_vals = generate_z_vals_and_depths(depth, self.N_sample, self.half_dist, self.jitter)

        rays_o,rays_d= generate_rays_half(pose, self.H, self.W, self.K, None,rayso_flag=1) ##  pts [N_rays, N_sample, 3]  viewdirs [H*W/4, 3]
        #print(rays_d.requires_grad,"1231231231")
        # t1=time()
        # dt0=t1-t0
        """if not len(self.nerf_list) == 0:
                lock.acquire()
                _nerf_state = self.nerf_list[-2]
                _estimator_state=self.nerf_list[-1]
                self.nerf.load_state_dict(_nerf_state)
                self.estimator.load_state_dict(_estimator_state)
                self.nerf = self.nerf.to(self.device)
                self.estimator=self.estimator.to(self.device)
                self.nerf_list[:] = []
                print("dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd")
                lock.release()"""

        #raw, out2 = minibatch(nerf_batch, self.nerf, pts, viewdirs)
        # t0 = time()
        #pred = render_pred(raw, out2, z_vals, self.H // 2, self.W // 2, is_flat=False)  #[H, W, 64] meaningless
        # t1 = time()
        # dt1=t1-t0
        #if step % 4 == 0:
        #print("sdasdasdasdasdsadasdddd")
        if other_device==None:
                queue.put([rays_o,rays_d, rgb, depths])####queue不需要加锁？？？
        else:
                queue.put([rays_o.to(other_device), rays_d.to(other_device), rgb.to(other_device), depths.to(other_device)])
        #return torch.cat([pred, self.feature_t], dim=-1).unsqueeze(0)#,dt0,dt1  # [1,H,W,67]

    def pred_ghost(self,pose,lock):
        """ if not len(self.nerf_list) == 0:
            lock.acquire()
            _nerf_state = self.nerf_list[-2]
            _estimator_state = self.nerf_list[-1]
            self.nerf.load_state_dict(_nerf_state)
            self.estimator.load_state_dict(_estimator_state)
            self.nerf = self.nerf.to(self.device)
            self.estimator = self.estimator.to(self.device)
            #print(self.nerf_list[-3],"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd")
            self.nerf_list[:] = []

            lock.release()"""
        #print(pose,"pooooooooooooooooooooooooooooooooooooose")
        """test_pos = torch.tensor([[-0.91766294, -0., -0.39735969, 0.03448477],
                                 [0., 1., -0., 0.18128426],
                                 [0.39735969, 0., -0.91766294, 3.99815345],
                                 [0., 0., 0., 1.]]).cuda()"""

        rays_o,rays_d= generate_rays_half(pose, self.H, self.W, self.K, None,rayso_flag=1)
        #print(rays_o,rays_d,"rrrar")
        ray=Rays(origins=rays_o,viewdirs=rays_d)
        """raw, out2 = minibatch(6912, self.nerf, pts, viewdirs)
        rgb_map, depth_map = render(raw, z_vals, self.H // 2, self.W // 2, is_flat=False)"""
        rgb, acc, depth, n_rendering_samples = render_image_with_occgrid(
            self.nerf,
            self.estimator,
            ray,
            # rendering options
            near_plane=0.0,
            #t_min=dep_t - 0.1,
            # t_max=dep_t+2,
            render_step_size=3e-3,
            render_bkgd=None,
            cone_angle=0.004,
            alpha_thre=1e-2,
        )
        #rgb=torch.nn.functional.interpolate(rgb_map,scale_factor=2)
        rgb_map = rgb.view(72, 96, -1)  # (rays_o.shape[0], rays_dshape[1], -1)
        depth_map = depth.view(72, 96)
        rgb=rgb_map[None,:].permute(0,3,1,2)#(1,3,72,96)
        rgb= torch.nn.functional.interpolate(rgb, (144, 192),mode='bilinear')
        self.save+=1
        dep = depth_map[None,None,:]
        dep = torch.nn.functional.interpolate(dep, (144, 192), mode='bilinear')


        return rgb,dep

    def nerf_train(self, queue):
        # nerf = nerf.to(device)
        # nerf.train()
        # optimizer = Adam(nerf.parameters(), lr=0.001)
        #radiance_field=self.nerf
        #estimator=self.estimator
        device=self.device
        #data_cache = []
        nerf_batch = 6912  # 10800

        last_undate = 0
        # aabb = torch.tensor([-2, -2, -2, 2, 2, 2] ,device=device)
        # aabb = torch.tensor([-2.5, -2.5, -2.5, 2.5, 2.5, 2.5], device=device)
        near_plane = 0.0
        far_plane = 6
        # dataset parameters

        test_dataset_kwargs = {"factor": 4}
        # model parameters
        grid_resolution = 128
        grid_nlvl = 3
        # render parameters
        render_step_size = 5e-3  # 5e-3
        alpha_thre = 1e-2
        cone_angle = 0.004
        # roi_aabb=torch.tensor([0.0,0.0,0.0,1.0,1.0,1.0],device='cuda:0')

        """estimator = OccGridEstimator(
            roi_aabb=aabb, resolution=grid_resolution, levels=grid_nlvl
        ).to(device)"""
        """grad_scaler = torch.cuda.amp.GradScaler(2 ** 10)


        #print(estimator.aabbs[-1], "sdfsdfsdfs")
        #print(radiance_field, "rrrrar")
        if self.count<20000:
            optimizer = torch.optim.Adam(
            self.nerf.parameters(), lr=1e-1, eps=1e-15, weight_decay=0
            )"""
        #else :
          #  optimizer = torch.optim.Adam(
          #      self.nerf.parameters(), lr=1e-3, eps=1e-15, weight_decay=0
         #   )
        self.nerf.train()
        self.estimator.train()
        """test_pos = torch.tensor([[-0.91766294, -0., -0.39735969, 0.03448477],
                                 [0., 1., -0., 0.18128426],
                                 [0.39735969, 0., -0.91766294, 3.99815345],
                                 [0., 0., 0., 1.]]).cuda()
        # print(pts.shape,images.shape)
        # print("ssseeeeasdqweqweqweqweqweqwee",count,len(data_cache))
        rays_o_test, rays_d_test = generate_rays_half(test_pos, 144, 192, K, None, rayso_flag=1)"""
        if True:
            """if self.count >=1000:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = 1e-3"""
            """if reset_list[-1]:  # 每个episode结束,将nerf reset
                lock_nerf.acquire()
                count = 0
                last_undate = 0
                del data_cache
                data_cache = []
                while not queue.empty():  ### 清空queue
                    queue.get()
                reset_list[-1] = False
                torch.cuda.empty_cache()
                estimator.reset()
                nerf_reset(radiance_field, lock, nerf_list, estimator)
                estimator = estimator.to(device)
                radiance_field = radiance_field.to(device)
                print("reset ok")
                # child_conn.send('nerf reset ok')
                lock_nerf.release()"""

            if not queue.empty():  # 每4个step,queue中增加一个
                def occ_eval_fn(x):
                    density = self.nerf.query_density(x)
                    return density * render_step_size
                data = queue.get()  ##取出queue中最新的元素，即新 增加的元素
                pixel_all = data[2].reshape(-1, 3)
                depth_all = data[3].reshape(-1, 1)
                # print(data[0].requires_grad,"rrrrrrrrrrrrrrrreeee")
                for i in range(5):
                    indice = select_samples(72, 96, 4096, device=device)
                    # indice_h,indice_w=indice%72,indice//72
                    ray = Rays(origins=data[0][indice, :], viewdirs=data[1][indice, :])
                    pixel = pixel_all[indice, :]
                    depth_img = depth_all[indice, :]



                    # update occupancy grid
                    self.estimator.update_every_n_steps(
                        step=self.count,
                        occ_eval_fn=occ_eval_fn,
                        occ_thre=1e-2,
                    )

                    # render
                    rgb, acc, depth, n_rendering_samples = render_image_with_occgrid(
                        self.nerf,
                        self.estimator,
                        ray,
                        # rendering options
                        near_plane=near_plane,
                        # t_min=dep_t-1,
                        # t_max=dep_t+1,
                        render_step_size=render_step_size,
                        render_bkgd=None,
                        cone_angle=cone_angle,
                        alpha_thre=alpha_thre,
                    )
                    # print(rgb,n_rendering_samples,"samp;e",count)
                    if n_rendering_samples == 0:
                       #print("wqeqweqweqweqweqw")
                       continue
                    # loss_nerf ,psnr= loss(rgb,depth, pixel,depth_img,False,False)
                    # ssim=ssim_loss(rgb.view(72,96,-1),pixel.view(72,96,-1))
                    loss_nerf = F.mse_loss(rgb, pixel) + F.mse_loss(depth, depth_img) * 0.2
                    if loss_nerf.requires_grad==False:
                        print(n_rendering_samples,self.count,"awqeqeqweqwe")
                        continue
                    # +0.05*ssim#
                    # print(pixel,"pixel")
                    self.optimizer.zero_grad(set_to_none=True)
                    # do not unscale it because we are using Adam.
                    grad_scaler.scale(loss_nerf).backward()
                    self.optimizer.step()
                    self.scheduler.step()
                    self.count += 1
                    """raw, out2 = minibatch(nerf_batch, nerf, data[0], data[1])
                    rgb_map, depth_map = render(raw, data[4], data[2].shape[0], data[2].shape[1], is_flat=False)"""
                    """loss_t, psnr = loss(rgb_map, depth_map, data[2], data[3], True, True)
                    optimizer.zero_grad()
                    loss_t.backward()
                    optimizer.step()"""
                    """if count==0:
                        for i in range(20):
                            raw, out2 = minibatch(nerf_batch, nerf, data[0], data[1])
                            rgb_map, depth_map = render(raw, data[4], data[2].shape[0], data[2].shape[1], is_flat=False)
                            loss_t, psnr = loss(rgb_map, depth_map, data[2], data[3], True, True)
                            optimizer.zero_grad()
                            loss_t.backward()
                            optimizer.step()
                            print("itttttttttttttttttttter")"""


                self.data_cache.append(data)

                if len(self.data_cache) > 0:  # >800步？？？？
                        data_cache = self.data_cache[-20:]
                #print(self.count, "cccccccccccccountsssssssssssssssssssssssssssssssss", len(data_cache), queue.empty())
                """if count - last_undate > 5:
                    lock.acquire()
                    radiance_field = radiance_field.cpu()
                    estimator = estimator.cpu()
                    if not len(nerf_list) == 0:
                        nerf_list[:] = []
                    # nerf_list.append(count)
                    nerf_list.append(deepcopy(radiance_field.state_dict()))
                    nerf_list.append(deepcopy(estimator.state_dict()))
                    lock.release()
                    # print(len(nerf_list),nerf_list[-1],nerf_list[-2],"nerrrrrrrrrrrrrrrrrrff")
                    radiance_field = radiance_field.to(device)
                    estimator = estimator.to(device)"""

                """if True:
                    # ray = Rays(origins=rays_o_test, viewdirs=rays_d_test)
                    # pixel = images.reshape(-1, 3).float()
                    # depth_img = depths.reshape(-1, 1)
                    # dep_t = depths.view(-1)

                    # render
                    rgb_test, acc_test, depth_test, n_rendering_samples = render_image_with_occgrid(
                        radiance_field,
                        estimator,
                        ray,
                        # rendering options
                        near_plane=near_plane,
                        # t_min=dep_t - 0.1,
                        # t_max=dep_t +2,
                        render_step_size=render_step_size,
                        render_bkgd=None,
                        cone_angle=cone_angle,
                        alpha_thre=alpha_thre,
                    )

                    rgb_testmap = rgb_test.view(72, 96, -1)

                    rgb_test = rgb_testmap.detach().cpu().numpy()

                    rgb_map = rgb.view(72, 96, -1)
                    rgb = rgb_map.detach().cpu().numpy()

                    rgb = rgb_map.detach().cpu().numpy()
                    images = pixel.view(72,96,-1).detach().cpu().numpy()
                    #dep = depth_map.detach().cpu().numpy()
                    import cv2
                    # print(dep)
                    #dep = np.clip(dep / 5., 0, 1) * 255
                    # dep=cv2.cvtColor(dep/10.,cv2.COLOR_RGB2GRAY)
                    # print(dep,dep.shape)
                    print(
                        "drawwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwww")
                    #dep = cv2.applyColorMap(dep.astype(np.uint8), cv2.COLORMAP_JET)
                    #cv2.imwrite("depth1.jpg", dep)
                    cv2.imwrite("true1.jpg", images[:, :, [2, 1, 0]] * 255)
                    cv2.imwrite("render1.jpg", rgb_test[:, :, [2, 1, 0]] * 255)"""

            if len(self.data_cache) > 0:
                # print(data_cache,"ccchoccc")
                for i in range(10):
                    rays_o, rays_d, images, depths = choice(self.data_cache)
                    """raw, out2 = minibatch(nerf_batch, nerf, pts, viewdirs)
                    rgb_map, depth_map = render(raw, z_vals, images.shape[0], images.shape[1], is_flat=False)"""
                    # print(depths)

                    indice = select_samples(72, 96, 4096, device=device)

                    ray = Rays(origins=rays_o[indice, :], viewdirs=rays_d[indice, :])
                    pixel = images.reshape(-1, 3)[indice, :]
                    depth_img = depths.reshape(-1, 1)[indice, :]

                    def occ_eval_fn(x):
                        density = self.nerf.query_density(x)

                        return density * render_step_size

                    # update occupancy grid
                    self.estimator.update_every_n_steps(
                        step=self.count,
                        occ_eval_fn=occ_eval_fn,
                        occ_thre=1e-2,
                    )

                    # render
                    rgb, acc, depth, n_rendering_samples = render_image_with_occgrid(
                        self.nerf,
                        self.estimator,
                        ray,
                        # rendering options
                        near_plane=near_plane,
                        # t_min=dep_t - 1,
                        # t_max=dep_t +1,
                        render_step_size=render_step_size,
                        render_bkgd=None,
                        cone_angle=cone_angle,
                        alpha_thre=alpha_thre,
                    )
                    if n_rendering_samples == 0:
                       continue
                    # loss_nerf ,psnr= loss(rgb, depth,pixel,depth_img,False,False)
                    # ssim = ssim_loss(rgb.view(72, 96, -1), pixel.view(72, 96, -1))

                    loss_nerf = F.mse_loss(rgb, pixel) + F.mse_loss(depth,depth_img) *0.2
                    if loss_nerf.requires_grad == False:
                        print(n_rendering_samples, self.count, "awqeqeqweqwe")
                        continue
                    # +F.l1_loss(depth,depth_img)#+0.05*ssim#
                    self.optimizer.zero_grad(set_to_none=True)
                    # do not unscale it because we are using Adam.
                    #print(self.count,self.optimizer.param_groups[0]['lr'],i,loss_nerf,rgb.shape,depth.shape,rgb[1])
                    grad_scaler.scale(loss_nerf).backward()
                    self.optimizer.step()
                    self.scheduler.step()
                    self.count += 1
                    ###rgb_map = rgb.view(72,96,-1)#(rays_o.shape[0], rays_dshape[1], -1)
                    ####depth_map = depth.view(72,96)#(data[2].shape[0], data[2].shape[1])

                    # print(depth_map)
                    # print("coooount",count,loss_nerf)


                """if self.count > 10 and self.count % 10 == 0:
                    print("yeeeeeeeeeeeeesssss")
                    rays_o, rays_d, images, depths = choice(self.data_cache)
                    ray = Rays(origins=rays_o, viewdirs=rays_d)

                    dep_t = depths.view(-1)
                    # ray = Rays(origins=rays_o_test, viewdirs=rays_d_test)
                    # pixel = images.reshape(-1, 3).float()
                    # depth_img = depths.reshape(-1, 1)
                    # dep_t = depths.view(-1)

                    # render
                    rgb_test, acc_test, depth_test, n_rendering_samples = render_image_with_occgrid(
                        self.nerf,
                        self.estimator,
                        ray,
                        # rendering options
                        near_plane=near_plane,
                        # t_min=dep_t - 0.1,
                        # t_max=dep_t +2,
                        render_step_size=render_step_size,
                        render_bkgd=None,
                        cone_angle=cone_angle,
                        alpha_thre=alpha_thre,
                    )

                    rgb_testmap = rgb_test.view(72, 96, -1)

                    rgb_test = rgb_testmap.detach().cpu().numpy()

                    
                    images = images.detach().cpu().numpy()
                    depth_map = depth_test.view(72, 96)
                    dep = depth_map.detach().cpu().numpy()
                    import cv2
                    # print(dep)
                    print(dep_t.view(72,96),"qweqeqweqw")
                    print(dep)
                    dep = np.clip(dep / 5., 0, 1) * 255

                    # dep=cv2.cvtColor(dep/10.,cv2.COLOR_RGB2GRAY)
                    # print(dep,dep.shape)
                    # print("drawwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwww")s
                    dep = cv2.applyColorMap(dep.astype(np.uint8), cv2.COLORMAP_JET)
                    cv2.imwrite("f/depth.jpg".format(self.count), dep)
                    cv2.imwrite("f/true{}.jpg".format(self.count), images[:, :, [2, 1, 0]] * 255)
                    cv2.imwrite("f/render{}.jpg".format(self.count), rgb_test[:, :, [2, 1, 0]] * 255)"""
    def nerf_reset(self,queue):
        """for layer in self.nerf.modules():
            if isinstance(layer, nn.Linear):
                # torch.nn.init.xavier_uniform_(layer.weight,gain=0.2)
                torch.nn.init.orthogonal_(layer.weight, gain=0.3)
                layer.bias.data.fill_(0)
        self.estimator.reset()"""
        del self.nerf
        del self.estimator
        del self.optimizer
        del self.scheduler
        self.data_cache=[]
        while not queue.empty():  ### 清空queue
            queue.get()
        torch.cuda.empty_cache()
        try:
            import tinycudann as tcnn
            tcnn.free_temporary_memory()
        except Exception:
            pass
        ab=4
        aabb = torch.tensor([-ab, -ab, -ab, ab, ab, ab], device="cuda:0")
        self.estimator = OccGridEstimator(
            roi_aabb=aabb, resolution=128, levels=3
        ).to("cuda:0")
        self.nerf = NGPRadianceField(aabb=self.estimator.aabbs[-1]).to("cuda:0")
        self.count=0
        self.optimizer = torch.optim.Adam(
            self.nerf.parameters(), lr=6e-3, eps=1e-15, weight_decay=0
        )
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=[1000, 2000, 3000], gamma=0.33)
        #print("Rrrreest")
        return queue


def all_rgb_sigma_fn(t_starts, t_ends, ray_indices,rays_o,rays_d,nerf_net,rgb=True) :
   """ Query rgb and density values from a user-defined radiance field. """
   t_origins = rays_o[ray_indices]  # (n_samples, 3)
   t_dirs = rays_d[ray_indices]  # (n_samples, 3)
   positions = t_origins + t_dirs * (t_starts + t_ends)[:, None] / 2.0
   sigma_rgb, out = nerf_net(positions, t_dirs)
   if rgb==True:
       return sigma_rgb[...,1:],sigma_rgb[...,0]
   else:
       return  sigma_rgb[...,0]


def nerf_reset(nerf, lock, nerf_list,estimator):
    for layer in nerf.modules():
        if isinstance(layer, nn.Linear):
            print("linnnnnnnnnnnnnnnnnnnnear")
            #torch.nn.init.xavier_uniform_(layer.weight,gain=0.2)
            torch.nn.init.orthogonal_(layer.weight,gain=0.3)
            layer.bias.data.fill_(0)
    lock.acquire()
    nerf = nerf.cpu()
    estimator=estimator.cpu()
    if not len(nerf_list) == 0:
        nerf_list[:] = []
    #nerf_list.append(0)
    nerf_list.append(deepcopy(nerf.state_dict()))
    nerf_list.append(deepcopy(estimator.state_dict()))
    lock.release()
from util import ssim_loss
import random

def select_samples(H, W, samples, device=None):
    if device is not None:
        return torch.randperm(H * W, device=device)[:int(samples)]
    indice = random.sample(range(H * W), int(samples))
    indice = torch.tensor(indice)
    return indice
"""def nerf_train(radiance_field, device, lock, queue, nerf_list, reset_list, child_conn,estimator,lock_nerf):
    #nerf = nerf.to(device)
    #nerf.train()
    #optimizer = Adam(nerf.parameters(), lr=0.001)
    data_cache = []
    nerf_batch = 6912#10800
    count = 0
    last_undate=0
    #aabb = torch.tensor([-2, -2, -2, 2, 2, 2] ,device=device)
    #aabb = torch.tensor([-2.5, -2.5, -2.5, 2.5, 2.5, 2.5], device=device)
    near_plane = 0.0
    far_plane = 6
    # dataset parameters

    test_dataset_kwargs = {"factor": 4}
    # model parameters
    grid_resolution = 128
    grid_nlvl = 3
    # render parameters
    render_step_size =5e-3#5e-3
    alpha_thre = 1e-2
    cone_angle = 0.004
   # roi_aabb=torch.tensor([0.0,0.0,0.0,1.0,1.0,1.0],device='cuda:0')


    grad_scaler = torch.cuda.amp.GradScaler(2 ** 10)

    radiance_field = NGPRadianceField(aabb=estimator.aabbs[-1]).to(device)
    print(estimator.aabbs[-1],"sdfsdfsdfs")
    print(radiance_field,"rrrrar")
    optimizer = torch.optim.Adam(
        radiance_field.parameters(), lr=1e-2, eps=1e-15, weight_decay=0
    )
    radiance_field.train()
    estimator.train()

    while True:

        if reset_list[-1]:  # 每个episode结束,将nerf reset
            lock_nerf.acquire()
            count = 0
            last_undate = 0
            del data_cache
            data_cache = []
            while not queue.empty():  ### 清空queue
                queue.get()
            reset_list[-1] = False
            torch.cuda.empty_cache()
            estimator.reset()
            nerf_reset(radiance_field, lock, nerf_list, estimator)
            estimator = estimator.to(device)
            radiance_field = radiance_field.to(device)
            print("reset ok")
            #child_conn.send('nerf reset ok')
            lock_nerf.release( )

        if not queue.empty():#每4个step,queue中增加一个

            data = queue.get()##取出queue中最新的元素，即新 增加的元素
            #print(data[0].requires_grad,"rrrrrrrrrrrrrrrreeee")
            indice=select_samples(72,96,1024)
            #indice_h,indice_w=indice%72,indice//72
            ray=Rays(origins=data[0][indice,:],viewdirs=data[1][indice,:])
            pixel=data[2].reshape(-1,3)
            depth_img=data[3].reshape(-1,1)
            dep_t=data[3].view(-1)
            pixel=pixel[indice,:]
            depth_img=depth_img[indice,:]

            def occ_eval_fn(x):
                density = radiance_field.query_density(x)
                return density * render_step_size

            # update occupancy grid
            estimator.update_every_n_steps(
                step=count,
                occ_eval_fn=occ_eval_fn,
                occ_thre=1e-2,
            )

            # render
            rgb, acc, depth, n_rendering_samples = render_image_with_occgrid(
                radiance_field,
                estimator,
                ray,
                # rendering options
                near_plane=near_plane,
                #t_min=dep_t-1,
                #t_max=dep_t+1,
                render_step_size=render_step_size,
                render_bkgd=None,
                cone_angle=cone_angle,
                alpha_thre=alpha_thre,
            )
            #print(rgb,n_rendering_samples,"samp;e",count)
            if n_rendering_samples == 0:
                continue
            #loss_nerf ,psnr= loss(rgb,depth, pixel,depth_img,False,False)
            #ssim=ssim_loss(rgb.view(72,96,-1),pixel.view(72,96,-1))
            loss_nerf=F.mse_loss(rgb,pixel)+F.mse_loss(depth,depth_img)*0.2
            # +0.05*ssim#
            #print(pixel,"pixel")
            optimizer.zero_grad()
            # do not unscale it because we are using Adam.
            grad_scaler.scale(loss_nerf).backward()
            optimizer.step()


            count += 1
            data_cache.append(data)

            if len(data_cache) > 0:  #  >800步？？？？
                data_cache = data_cache[-20:]
                torch.cuda.empty_cache()
            print(count,"cccccccccccccountsssssssssssssssssssssssssssssssss",len(data_cache),queue.empty())
            if count-last_undate > 5:
                lock.acquire()
                radiance_field = radiance_field.cpu()
                estimator=estimator.cpu()
                if not len(nerf_list) == 0:
                    nerf_list[:] = []
                #nerf_list.append(count)
                nerf_list.append(deepcopy(radiance_field.state_dict()))
                nerf_list.append(deepcopy(estimator.state_dict()))
                lock.release()
                #print(len(nerf_list),nerf_list[-1],nerf_list[-2],"nerrrrrrrrrrrrrrrrrrff")
                radiance_field = radiance_field.to(device)
                estimator=estimator.to(device)

                last_undate = count
                #print("ssseeeee",count,len(data_cache))


        elif len(data_cache) >0:
            #print(data_cache,"ccchoccc")
            rays_o, rays_d, images, depths = choice(data_cache)
      
            #print(depths)

            indice = select_samples(72, 96, 1024)
            ray = Rays(origins=rays_o[indice,:], viewdirs=rays_d[indice,:])
            pixel = images.reshape(-1, 3)
            depth_img=depths.reshape(-1,1)
            pixel=pixel[indice,:]
            depth_img=depth_img[indice,:]
            dep_t=depths.view(-1)
            def occ_eval_fn(x):
                density = radiance_field.query_density(x)
                return density * render_step_size

            # update occupancy grid
            estimator.update_every_n_steps(
                step=count,
                occ_eval_fn=occ_eval_fn,
                occ_thre=1e-2,
            )

            # render
            rgb, acc, depth, n_rendering_samples = render_image_with_occgrid(
                radiance_field,
                estimator,
                ray,
                # rendering options
                near_plane=near_plane,
                #t_min=dep_t - 1,
                #t_max=dep_t +1,
                render_step_size=render_step_size,
                render_bkgd=None,
                cone_angle=cone_angle,
                alpha_thre=alpha_thre,
            )
            if n_rendering_samples == 0:
                continue
            #loss_nerf ,psnr= loss(rgb, depth,pixel,depth_img,False,False)
            #ssim = ssim_loss(rgb.view(72, 96, -1), pixel.view(72, 96, -1))

            loss_nerf=F.mse_loss(rgb,pixel)+F.mse_loss(depth,depth_img)*0.2#+F.l1_loss(depth,depth_img)#+0.05*ssim#
            optimizer.zero_grad()
            # do not unscale it because we are using Adam.
            grad_scaler.scale(loss_nerf).backward()
            optimizer.step()

            ###rgb_map = rgb.view(72,96,-1)#(rays_o.shape[0], rays_dshape[1], -1)
            ####depth_map = depth.view(72,96)#(data[2].shape[0], data[2].shape[1])

            #print(depth_map)
           # print("coooount",count,loss_nerf)
            count += 1



        if count>10 and count%50==0:
                rays_o, rays_d, images, depths = choice(data_cache)
                ray = Rays(origins=rays_o, viewdirs=rays_d)

                dep_t = depths.view(-1)
                #ray = Rays(origins=rays_o_test, viewdirs=rays_d_test)
                # pixel = images.reshape(-1, 3).float()
               # depth_img = depths.reshape(-1, 1)
               # dep_t = depths.view(-1)

                # render
                rgb_test, acc_test, depth_test, n_rendering_samples = render_image_with_occgrid(
                    radiance_field,
                    estimator,
                    ray,
                    # rendering options
                    near_plane=near_plane,
                     #t_min=dep_t - 0.1,
                    # t_max=dep_t +2,
                    render_step_size=render_step_size,
                    render_bkgd=None,
                    cone_angle=cone_angle,
                    alpha_thre=alpha_thre,
                )

                rgb_testmap = rgb_test.view(72, 96, -1)

                rgb_test = rgb_testmap.detach().cpu().numpy()

      
                images=images.detach().cpu().numpy()
                depth_map=depth_test.view(72,96)
                dep=depth_map.detach().cpu().numpy()
                import cv2
                #print(dep)
                dep=np.clip(dep/5.,0,1)*255
                #dep=cv2.cvtColor(dep/10.,cv2.COLOR_RGB2GRAY)
                #print(dep,dep.shape)
                #print("drawwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwww")
                dep = cv2.applyColorMap(dep.astype(np.uint8), cv2.COLORMAP_JET)
                cv2.imwrite("f/depth.jpg".format(count),dep)
                cv2.imwrite("f/eqwe/true{}.jpg".format(count),images[:,:,[2,1,0]]*255)
                cv2.imwrite("f/eqwe/render{}.jpg".format(count),rgb_test[:,:,[2,1,0]]*255)"""






"""def nerf_train_for_test(nerf, device, lock, queue, nerf_list, reset_list, child_conn):
    nerf = nerf.to(device)
    nerf.train()
    optimizer = Adam(nerf.parameters(), lr=0.001)
    data_cache = []
    nerf_batch = 10800
    count = 0
    last_undate=0
    nerf_train_dt=0
    nerf_train_count=0
    while True:
        if not queue.empty():
            data = queue.get()
            raw, out2 = minibatch(nerf_batch, nerf, data[0], data[1])
            rgb_map, depth_map = render(raw, data[4], data[2].shape[0], data[2].shape[1], is_flat=False)
            loss_t, psnr = loss(rgb_map, depth_map, data[2], data[3], True, True)
            optimizer.zero_grad()
            loss_t.backward()
            optimizer.step()
            count += 1
            data_cache.append(data)
            if len(data_cache) > 200:
                data_cache = data_cache[20:]
                torch.cuda.empty_cache()

            if count-last_undate > 5:
                lock.acquire()
                nerf = nerf.cpu()
                if not len(nerf_list) == 0:
                    nerf_list[:] = []
                nerf_list.append(deepcopy(nerf.state_dict()))
                lock.release()
                nerf = nerf.to(device)
                last_undate = count

        if len(data_cache) >0:
            t0 = time()
            pts, viewdirs, images, depths, z_vals = choice(data_cache)
            raw, out2 = minibatch(nerf_batch, nerf, pts, viewdirs)
            rgb_map, depth_map = render(raw, z_vals, images.shape[0], images.shape[1], is_flat=False)
            loss_t, psnr = loss(rgb_map, depth_map, images, depths, True, True)
            optimizer.zero_grad()
            loss_t.backward()
            optimizer.step()
            t1 = time()
            nerf_train_dt += t1-t0
            nerf_train_count += 1
            count += 1

        if reset_list[-1]:
            count =0
            last_undate=0
            del data_cache
            data_cache = []
            print('nerf train',nerf_train_dt/nerf_train_count)
            nerf_train_dt=0
            nerf_train_count=0
            while not queue.empty():  ### 清空queue
                queue.get()
            reset_list[-1] = False
            # torch.cuda.empty_cache()
            nerf_reset(nerf, lock, nerf_list)
            nerf = nerf.to(device)
            child_conn.send('nerf reset ok')

"""
"""def model_train(model, device, lock, source, summary_path, model_path, _flag):
    model = model.to(device)
    model.train()
    init_lr = 5e-6
    optimizer = Adam(model.parameters(), lr=init_lr)
    writer = SummaryWriter(summary_path)
    flag = False
    num = 0
    batchSize = 128
    total_p, total_t = 0, 0
    _count = 0
    episode = 0
    stats = {'policy_loss':[], 'pred_loss':[], 'learning_rate':[]}
    print(len(source) > 0)
    while True:
        if len(source) > 0:
            lock.acquire()
            _action = np.array([tt.action for tt in source], dtype=np.long)
            indexl = np.where(_action == 1)[0]
            indexr = np.where(_action == 2)[0]
            indexf = np.where(_action == 0)[0]
            mean = ((len(indexl) + len(indexr))*5) // 6
            if len(indexf) > mean:
                indexf = np.random.choice(indexf, mean)
            index_ = np.concatenate([indexl, indexf,indexr], 0)
            action = []
            state = []
            out_pred = []
            label = []
            for _i in range(len(source)):
                if _i in index_:
                    action.append(source[_i].action)
                    state.append(source[_i].state)
                    out_pred.append(source[_i].prd_map)#######用的是存好的nerf信息
                    label.append(source[_i].label)

            action = torch.from_numpy(np.array(action, dtype=np.long)).view(-1,1).to(device)
            state = torch.from_numpy(np.concatenate(state, 0)).float().to(device)
            out_pred = torch.cat(out_pred, dim=0).to(device)
            label = torch.from_numpy(np.stack(label, 0)).to(device)
            flag = True
            num = label.shape[0]
            print('length:',num, len(indexl), len(indexr),len(indexf))
            source[:] = []
            lock.release()
            torch.cuda.empty_cache()
        if flag:
            _count=0
            total_p, total_t = 0, 0
            for index in BatchSampler(SubsetRandomSampler(range(num)), batchSize, False):
                action_prob,pred = model(x=state[index], out_pred=out_pred[index], type='training')
                action_loss = F.cross_entropy(action_prob, action[index].view(-1))
                theta_loss = F.l1_loss(pred, label[index])
                loss = action_loss + theta_loss
                optimizer.zero_grad()  # Delete old gradients
                loss.backward()  # Perform backward step to compute new gradients
                nn.utils.clip_grad_norm_(model.parameters(), 0.6)  # Clip gradients
                optimizer.step()  # Perform training step based on gradients
                total_p += action_loss
                total_t += theta_loss
                _count += 1
            episode += 1
            lr = adjust_learning_rate(init_lr,1e7,episode,optimizer)
            stats['policy_loss'].append(total_p.cpu().item()/_count)
            stats['pred_loss'].append(total_t.cpu().item()/_count)
            stats['learning_rate'].append(lr)
            #writeSummary(writer,stats, episode)
            if episode % 1000 == 0:
                torch.save(model.state_dict(), model_path + str(episode) + '.pkl')
"""
