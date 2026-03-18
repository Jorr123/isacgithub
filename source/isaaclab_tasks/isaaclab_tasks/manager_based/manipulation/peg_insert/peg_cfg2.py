# peg_insert_env_cfg.py

import math
from dataclasses import MISSING
import torch

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG


import isaaclab.utils.math as math_utils

def openvla_proprio_obs(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
    """
    Returns [x, y, z, roll, pitch, yaw, gripper_width]
    OpenVLA expects Euler angles (XYZ), not Quaternions.
    """
    asset = env.scene[asset_cfg.name]
    

    hand_pose = asset.data.body_pose_w[:, asset_cfg.body_ids[0]]

    pos = hand_pose[:, :3]
    quat = hand_pose[:, 3:7] # (w, x, y, z) in Isaac Lab
    

    roll, pitch, yaw = math_utils.euler_xyz_from_quat(quat)
    

    gripper_width = asset.data.joint_pos[:, -2:].sum(dim=1, keepdim=True)
    
    return torch.cat([
        pos, 
        roll.unsqueeze(1), 
        pitch.unsqueeze(1), 
        yaw.unsqueeze(1), 
        gripper_width
    ], dim=-1)

def get_relative_transform(env: ManagerBasedRLEnv, handle_a: str, handle_b: str):
    """Get the position of B relative to A."""
    asset_a = env.scene[handle_a]
    asset_b = env.scene[handle_b]
    
    pos_a = asset_a.data.root_pos_w
    pos_b = asset_b.data.root_pos_w
    
    return pos_a - pos_b


def gripper_pos_obs(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
    """Observation: Returns only the gripper finger positions (last 2 joints)."""

    asset = env.scene[asset_cfg.name]

    return asset.data.joint_pos[:, -2:]

def dist_to_hole(env: ManagerBasedRLEnv, asset_cfg_a: SceneEntityCfg, asset_cfg_b: SceneEntityCfg):
    """Calculates simple Euclidean distance between Peg and Hole."""
    diff = get_relative_transform(env, asset_cfg_a.name, asset_cfg_b.name)
    return torch.norm(diff, dim=-1)

def success_check(env: ManagerBasedRLEnv, threshold: float, asset_cfg_a: SceneEntityCfg, asset_cfg_b: SceneEntityCfg):
    """Success if Peg is within 'threshold' meters of Hole center."""
    peg = env.scene["peg"]
    hole = env.scene["hole"]

    hole_pos = hole.data.root_pos_w[0, :3].squeeze()
    peg_pos = peg.data.root_pos_w[0, : 3].squeeze()

    error = peg_pos - hole_pos

    xy_err = torch.norm(error[:2])
    z_err = abs(error[2])

    # print(f"xy_err: {xy_err}")
    # print(f"z_err: {z_err}")

    if xy_err < 0.00075 and z_err < 0.053:
        return True
    else:
        return False


def reset_peg_to_hand(env: ManagerBasedRLEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, offset: tuple, rot_offset_deg: tuple = (0.0, 0.0, 0.0)):
    """Teleports the peg to the gripper with a manual position AND rotation offset."""

    robot = env.scene["robot"]
    hand_body_idx = robot.find_bodies("panda_hand")[0]
    
    hand_pos = robot.data.body_state_w[env_ids, hand_body_idx, :3]
    hand_quat = robot.data.body_state_w[env_ids, hand_body_idx, 3:7]
    

    from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

    offset_vec = torch.tensor(offset, device=env.device).repeat(len(env_ids), 1)

    pos_offset_world = quat_apply(hand_quat, offset_vec)
    peg_pos = hand_pos + pos_offset_world
    

    r, p, y = rot_offset_deg
    rads = torch.tensor([math.radians(r), math.radians(p), math.radians(y)], device=env.device)
    rot_offset_quat = quat_from_euler_xyz(rads[0], rads[1], rads[2]).repeat(len(env_ids), 1)
    

    peg_rot = quat_mul(hand_quat, rot_offset_quat)


    peg = env.scene[asset_cfg.name]
    peg.write_root_pose_to_sim(torch.cat([peg_pos, peg_rot], dim=-1), env_ids)
    peg.write_root_velocity_to_sim(torch.zeros_like(peg.data.root_vel_w[env_ids]), env_ids)

    
ASSET_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Factory"

RESET_POS = (0.450, -0.029, 0.201)
# 3.14 rad around X is [0, 1, 0, 0] in (w, x, y, z)
RESET_QUAT = (0.0, 1.0, 0.0, 0.0)
@configclass
class PegInsertSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )

    # --- Table ---
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55, 0.0, 0.0), rot=(0.70711, 0.0, 0.0, 0.70711)),
    )

    # --- Robot (Franka) ---
    # robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0), 
        rot=(1.0, 0.0, 0.0, 0.0), 
        joint_pos={
            "panda_joint1": 0.0143,
            "panda_joint2": 0.1325,
            "panda_joint3": -0.0563,
            "panda_joint4": -2.6712,
            "panda_joint5": 0.0361,
            "panda_joint6": 2.8951,
            "panda_joint7": 0.7065,
            "panda_finger_joint.*": 0.004, # Gripper slightly closed
        },
    )
)

    robot.rigid_props = sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        )
    
    # --- The Peg (FIXED) ---
    peg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Peg",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/factory_peg_8mm.usd",
     
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                # disable_gravity=True,
                # solver_position_iteration_count=16,
                # solver_velocity_iteration_count=1,
                disable_gravity=True,
                max_depenetration_velocity=5.0,
                linear_damping=1.0,
                angular_damping=1.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=3666.0,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=192,
                solver_velocity_iteration_count=1,
                max_contact_impulse=1e32,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.5, 0.0, 0.05), joint_pos={}, joint_vel={}),
        actuators={}
    )

    # --- The Hole (FIXED) ---
    hole = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Hole",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/factory_hole_8mm.usd",
            # [CRITICAL FIX] Also disable articulation for the hole to stop the "Static Joint" warning
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True # Static object
                # disable_gravity=False,
                # max_depenetration_velocity=5.0,
                # linear_damping=0.0,
                # angular_damping=0.0,
                # max_linear_velocity=1000.0,
                # max_angular_velocity=3666.0,
                # enable_gyroscopic_forces=True,
                # solver_position_iteration_count=192,
                # solver_velocity_iteration_count=1,
                # max_contact_impulse=1e32,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0)),
    )


    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=38.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 10.0),
        ),
        width=224,
        height=224,
        data_types=["rgb"],
        update_period=0,
        offset=CameraCfg.OffsetCfg(
            pos=(0.93, 0.00344, 0.445),
            rot=(0.27131, -0.64716, -0.65462 ,0.28115 ), #(x, -w, -z, y)
        ),
    )
    
    wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam", 
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=23.0, 
            horizontal_aperture=20.955,
            clipping_range=(0.01, 10.0), 
        ),
        width=224,
        height=224,
        data_types=["rgb"],
        update_period=0,
        offset=CameraCfg.OffsetCfg(
            pos=(0.03186, 0.00224, 0.05632), 
            rot=(0.71969, -0.07151, -0.05861, 0.68811), 
        ),
    )



from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

@configclass
class ActionsCfg:
    arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
        )

    gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
        )



@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Image for OpenVLA
        image = ObsTerm(
            func=mdp.image,
            params={"sensor_cfg": SceneEntityCfg("camera"), "data_type": "rgb", "normalize": False},
        )

        proprio = ObsTerm(
            func=openvla_proprio_obs,  # Your custom function
            params={"asset_cfg": SceneEntityCfg("robot", body_names="panda_hand")}
        )

        wrist_image = ObsTerm(
            func=mdp.image, 
            params={"sensor_cfg": SceneEntityCfg("wrist_camera"), "data_type":"rgb", "normalize": False},
            
        )


        # Proprioception
        # joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        # joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.2)
        # gripper_pos = ObsTerm(
        #     func=gripper_pos_obs,  
        #     params={"asset_cfg": SceneEntityCfg("robot")},
        # )
        
        # eef_pose = ObsTerm(
        #     func=mdp.body_pose_w,
        #     params={"asset_cfg": mdp.SceneEntityCfg("robot", body_names="panda_hand")}
        # )


        # actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()

@configclass
class EventCfg:
    # Reset scene
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params= {
        "reset_joint_targets":True
    })
    
    reset_robot_joints_noise = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"]),
          
            "position_range": (-0.025, 0.025), 
            "velocity_range": (0.0, 0.0),
        },
    )


    reset_peg_to_hand = EventTerm(
        func=reset_peg_to_hand, e
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("peg"),
        
            "offset": (0.0, 0.0, 0.1), 
            "rot_offset_deg": (0.0, 0.8, 0.0),
        },
    )

    # Randomize peg slightly
    reset_hole_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.03, 0.08), "y": (-0.09, 0.09)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            },
            "asset_cfg": SceneEntityCfg("hole"),
        },
    )

    reset_gripper_tight = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_finger.*"]),
            # We use a range of (0, 0) to force it to exactly 0 (Closed)
            "position_range": (0.0, 0.0), 
            "velocity_range": (0.0, 0.0),
        },
    )

    
@configclass
class RewardsCfg:
    # Reward for getting closer to the hole
    approach_hole = RewTerm(
        func=dist_to_hole, # <--- Uses the function we defined at the top
        weight=-2.0,
        params={
            "asset_cfg_a": SceneEntityCfg("peg"),
            "asset_cfg_b": SceneEntityCfg("hole")
        }
    )

@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


    success = DoneTerm(
        func=success_check, 
        params={
            "threshold": 0.02,
            "asset_cfg_a": SceneEntityCfg("peg"),
            "asset_cfg_b": SceneEntityCfg("hole"),
        },
    )


@configclass
class PegInsertEnvCfg(ManagerBasedRLEnvCfg):
    scene: PegInsertSceneCfg = PegInsertSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 5.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        # Physics settings
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625