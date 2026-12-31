import torch

TIME_DEBUG = False

# this wrapper comes after vectorenv
from env_utils.env_wrapper.graph import Graph
from env_utils.env_wrapper.env_graph_wrapper import GraphWrapper
from scipy.spatial.transform import  Rotation as R
import quaternion as q
import numpy as np
def euler2rot(euler):
    r=R.from_euler('xyz',euler,degrees=True)
    rotation_matrix=r.as_matrix()
    return rotation_matrix

class BCWrapper(GraphWrapper):
    metadata = {'render.modes': ['rgb_array']}
    def __init__(self,exp_config, batch_size):
        self.is_vector_env = True
        self.num_envs = batch_size
        self.B = self.num_envs

        self.input_shape = (64, 256)
        self.feature_dim = 512
        self.scene_data = exp_config.scene_data
        self.torch = exp_config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.GPU_GPU
        self.torch_device = 'cuda:' + str(exp_config.TORCH_GPU_ID) if torch.cuda.device_count() > 0 else 'cpu'
        self.visual_encoder_type = getattr(exp_config, 'visual_encoder_type', 'unsupervised')
       # self.visual_encoder = self.load_visual_encoder(self.visual_encoder_type, self.input_shape, self.feature_dim).to(self.torch_device)
        self.visual_encoder, self.compre_emb = self.load_visual_encoder(self.visual_encoder_type, self.input_shape,
                                                                        self.feature_dim)
        self.visual_encoder = self.visual_encoder.to(self.torch_device)
        self.compre_emb = self.compre_emb.to(self.torch_device)
        self.graph = Graph(exp_config, self.B, self.torch_device)
        self.hfov = float(exp_config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV)
        self.delta_ori_list = np.linspace(self.hfov / 2.0, -self.hfov / 2.0, 7)
        mem_cfg = getattr(exp_config, 'memory', None)
        self.th = float(getattr(exp_config, 'graph_th', getattr(exp_config, 'th', getattr(mem_cfg, 'sim_th', 0.5))))
        self.sim_dist_th = float(getattr(mem_cfg, 'sim_dist_th', 1.5))
        self.odom_dist_th = float(getattr(mem_cfg, 'odom_dist_th', 1.2))
        self.last_node_odom_dist_th = float(getattr(mem_cfg, 'last_node_odom_dist_th', 1.0))
        self.last_node_sim_dist_th = float(getattr(mem_cfg, 'last_node_sim_dist_th', 2.0))
        self.num_agents = exp_config.NUM_AGENTS
        self.need_goal_embedding = 'wo_Fvis' in exp_config.POLICY
        self.localize_mode = 'predict'
        self.reset_all_memory()

    def step(self, batch,nerf_proc,queue):
        demo_rgb_t, demo_depth_t, positions_t, target_img, t, mask,rotation_t = batch   #rgb [1,144,192,3]  depth [1,144,192,1]  position [1,3]  rotation[1,4]
        obs_batch = {}
        obs_batch['step'] = t
        obs_batch['target_goal'] = target_img
        obs_batch['panoramic_rgb'] = demo_rgb_t
        obs_batch['panoramic_depth'] = demo_depth_t
        obs_batch['position'] = positions_t
        #print(obs_batch['panoramic_rgb'].shape,"ssssh")
        #print(positions_t,"pooooss")
        curr_vis_embedding = self.embed_obs(obs_batch)
        dep_argmax,dep_index=self.localize(curr_vis_embedding, obs_batch['position'].detach().cpu().numpy(), t, mask,obs_batch['panoramic_depth'].detach().cpu().numpy())
        if nerf_proc is not None:

            if int(t.item())%3==1:
                #pos = positions_t.cpu().numpy()
                #rot = self.rotation#rotation_t.cpu().numpy()
                pos = positions_t.cpu().numpy()
                rot = rotation_t.cpu().numpy()
                pos_matT=np.eye(4)
                #print(pos,"posssssssssssssssss")
                pos_matT[:3,:3] = q.as_rotation_matrix(np.array(q.from_float_array(rot[0])))
                pos_matT[:3,-1]=pos[0].reshape(-1,3)
                pos_matT=torch.from_numpy(pos_matT).to("cuda:0")
                with torch.no_grad():
                    nerf_proc.memory_process(demo_rgb_t/255.0,demo_depth_t,pos_matT, queue, nerf_batch=6912, other_device="cuda:0")
                #print("qwerterrtretrtrtrtrtrtrtrtrtrtrtr")
                #nerf_proc.pred_ghost(pos,lock)
            nerf_proc.nerf_train(queue)
            if len(dep_index[0]) and int(t.item())>3:#t%10==0:#
               # pos = positions_t.cpu().numpy()
                pos = positions_t.cpu().numpy()
                rot = rotation_t.cpu().numpy()
                #print(dep_index ,"********************************************",t)
                with torch.no_grad():
                   self.ghost_node(dep_argmax, dep_index, pos, rot, nerf_proc, t, None)
        """if  int(t.item())%3==1:
            pos = positions_t.cpu().numpy()
            rot = rotation_t.cpu().numpy()
            pos_matT=np.eye(4)
            #print(pos,"posssssssssssssssss")
            pos_matT[:3,:3] = q.as_rotation_matrix(np.array(q.from_float_array(rot[0])))
            pos_matT[:3,-1]=pos[0].reshape(-1,3)
            pos_matT=torch.from_numpy(pos_matT).to("cuda:0")
            with torch.no_grad():
                nerf_proc.memory_process(demo_rgb_t/255.0,demo_depth_t,pos_matT,lock, queue, nerf_batch=6912, other_device="cuda:0")
"""
        #print(dep_index,"deeeeeeepppp")
        #if len(dep_index[0]):
        """if len(dep_index[0]):
            pos = positions_t.cpu().numpy()
            rot = rotation_t.cpu().numpy()
            #print(dep_index ,"********************************************",t)
            with torch.no_grad():
                self.ghost_node(dep_argmax,dep_index,pos,rot,t,curr_vis_embedding)"""

        global_memory_dict = self.get_global_memory()
        obs_batch = self.update_obs(obs_batch, global_memory_dict)
        obs_batch['curr_embedding'] = curr_vis_embedding
        return obs_batch
