from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.devices import DevicesCfg
from isaaclab.devices.gamepad import Se3GamepadCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import CameraCfg

import isaaclab.envs.mdp as mdp

import math


##
# Pre-defined configs
##
from isaaclab_assets import FRANKA_PANDA_CFG  # isort: skip
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG  # isort: skip
ASSET_DIR = f"{ISAACLAB_NUCLEUS_DIR}/Factory"

@configclass
class FixedAssetCfg:
    usd_path: str = ""
    diameter: float = 0.0
    height: float = 0.0
    base_height: float = 0.0  # Used to compute held asset CoM.
    friction: float = 0.75
    mass: float = 0.05


@configclass
class HeldAssetCfg:
    usd_path: str = ""
    diameter: float = 0.0  # Used for gripper width.
    height: float = 0.0
    friction: float = 0.75
    mass: float = 0.05

@configclass
class Peg8mm(HeldAssetCfg):
    usd_path = f"{ASSET_DIR}/factory_peg_8mm.usd"
    diameter = 0.007986
    height = 0.050
    mass = 0.019


@configclass
class Hole8mm(FixedAssetCfg):
    usd_path = f"{ASSET_DIR}/factory_hole_8mm.usd"
    diameter = 0.0081
    height = 0.025
    base_height = 0.0


@configclass
class PegInsertSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path = '/World/ground', 
        spawn=sim_utils.GroundPlaneCfg(), 
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55, 0.0, 0.0)),
    )

    robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )

    peg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Peg",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/factory_peg_8mm.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.05)),
    )

    # 5. [NEW] The Hole (Rigid Object - Static)
    hole = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Hole",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/factory_hole_8mm.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True # Hole shouldn't move
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.2, 0.03)),
    )

    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 10.0),
        ),
        width=224,
        height=224,
        data_types=["rgb"],
        update_period=0,
        offset=CameraCfg.OffsetCfg(
            pos=(0.7, 0.0, 0.6),
            rot=(0.0, 0.707, 0.0, 0.707),  # tilted down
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
class EventCfg:
    # 1. Reset everything to default (robot home, objects default)
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    # 2. Reposition the Peg (Randomize it slightly on the table or put in hand)
    # Option A: Spawn on table to pick it up (Harder)
    reset_peg_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            "asset_cfg": SceneEntityCfg("peg"),
        },
    )
    
    # Option B: Spawn attached to gripper (Easier - Pure Insertion task)
    # This requires a custom function to snap peg to gripper, or precise coordinate math.

# @configclass
# class TerminationsCfg:
#     """Termination terms for the MDP."""

#     time_out = DoneTerm(func=mdp.time_out, time_out=True)

@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    success = DoneTerm(
        func=mdp.threshold,
        params={
            "metric": mdp.relative_depth,
            "threshold": 0.02,
            "asset_cfg_a": SceneEntityCfg("peg"),
            "asset_cfg_b": SceneEntityCfg("hole"),
        },
    )



# @configclass
# class ObservationsCfg:
#     policy: ObsGroup = ObsGroup(
#         obs_term={
#             "joint_pos": ObsTerm(func=mdp.joint_pos_rel),
#             "joint_vel": ObsTerm(func=mdp.joint_vel_rel),
#             # Standard pose retrieval
#             "peg_pose": ObsTerm(
#                 func=mdp.root_pos_w,
#                 params={"asset_cfg": SceneEntityCfg("peg")},
#             ),
#             "hole_pose": ObsTerm(
#                 func=mdp.root_pos_w,
#                 params={"asset_cfg": SceneEntityCfg("hole")},
#             ),
#             # For OpenVLA, you often just need the image. 
#             # In IsaacLab, we usually grab images via the data_collector, 
#             # but you can add it here if using a custom wrapper.
#             "image": ObsTerm(
#                  func=mdp.image,
#                  params={"sensor_cfg": SceneEntityCfg("tilted_camera"), "data_type": "rgb"},
#             )
#         }
#     )


@configclass
class ObservationsCfg:
    """Observation specifications for the peg insertion task."""

    # ---------------------------------------------------------
    # Policy observations (what OpenVLA sees)
    # ---------------------------------------------------------
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy (OpenVLA-compatible)."""

        # -----------------------------------------------------
        # Vision (primary modality)
        # -----------------------------------------------------
        image = ObsTerm(
            func=mdp.image,
            params={
                "sensor_cfg": SceneEntityCfg("tilted_camera"),
                "data_type": "rgb",
            },
        )

        # -----------------------------------------------------
        # Proprioception
        # -----------------------------------------------------
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
        )

        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.2,
        )

        # -----------------------------------------------------
        # Gripper state
        # -----------------------------------------------------
        gripper_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "joint_names": ["panda_finger.*"],
            },
        )

        # -----------------------------------------------------
        # Previous action (helps temporal smoothness)
        # -----------------------------------------------------
        actions = ObsTerm(
            func=mdp.last_action,
        )

        def __post_init__(self):
            # No noise for vision-language training
            self.enable_corruption = False

            # Concatenate low-dimensional terms
            # (image is handled separately by the encoder)
            self.concatenate_terms = True

    # ---------------------------------------------------------
    # Optional: privileged observations (NOT for OpenVLA)
    # ---------------------------------------------------------
    @configclass
    class CriticCfg(ObsGroup):
        """Privileged observations (for debugging / RL fine-tuning)."""

        peg_pos = ObsTerm(
            func=mdp.root_pos_w,
            params={"asset_cfg": SceneEntityCfg("peg")},
        )

        hole_pos = ObsTerm(
            func=mdp.root_pos_w,
            params={"asset_cfg": SceneEntityCfg("hole")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # ---------------------------------------------------------
    # Bind observation groups
    # ---------------------------------------------------------
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# @configclass
# class RewardsCfg:
#     alive = RewTerm(func=mdp.is_alive, weight=0.0)


@configclass
class RewardsCfg:
    # 1. Approach Reward (Distance between peg tip and hole)
    # Use standard L2 distance if you don't have custom logic
    approach_hole = RewTerm(
        func=mdp.position_command_error, # Placeholder: Replace with custom distance func
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "target_cfg": SceneEntityCfg("hole")}
    )

    # 2. Alignment (Dot product of Z-axes)
    alignment = RewTerm(
        func=mdp.orientation_error, # You likely need a custom one for Object-to-Object
        weight=-1.0,
        params={
            "asset_cfg_a": SceneEntityCfg("peg"),
            "asset_cfg_b": SceneEntityCfg("hole")
        }
    )

    # 3. Success (Binary large reward)
    success = RewTerm(
        func=mdp.check_insertion_depth, # Custom function needed
        weight=100.0,
        params={"threshold": 0.02}
    )

# @configclass
# class RewardsCfg:
#     """Reward terms for peg insertion."""

#     # ------------------------------------------------------------------
#     # 1. XY alignment (dense, critical early)
#     # ------------------------------------------------------------------
#     xy_alignment = RewTerm(
#         func=mdp.distance_xy,
#         weight=-5.0,
#         params={
#             "asset_cfg_a": SceneEntityCfg("peg"),
#             "asset_cfg_b": SceneEntityCfg("hole"),
#         },
#     )

#     # ------------------------------------------------------------------
#     # 2. Z distance to hole opening (approach reward)
#     # ------------------------------------------------------------------
#     z_distance = RewTerm(
#         func=mdp.distance_z,
#         weight=-3.0,
#         params={
#             "asset_cfg_a": SceneEntityCfg("peg"),
#             "asset_cfg_b": SceneEntityCfg("hole"),
#         },
#     )

#     # ------------------------------------------------------------------
#     # 3. Orientation alignment (peg axis vs hole axis)
#     # ------------------------------------------------------------------
#     orientation_alignment = RewTerm(
#         func=mdp.orientation_error,
#         weight=-2.0,
#         params={
#             "asset_cfg_a": SceneEntityCfg("peg"),
#             "asset_cfg_b": SceneEntityCfg("hole"),
#         },
#     )

#     # ------------------------------------------------------------------
#     # 4. Insertion depth reward (positive once inside)
#     # ------------------------------------------------------------------
#     insertion_depth = RewTerm(
#         func=mdp.relative_depth,
#         weight=6.0,
#         params={
#             "asset_cfg_a": SceneEntityCfg("peg"),
#             "asset_cfg_b": SceneEntityCfg("hole"),
#             "axis": "z",
#             "clamp": True,
#         },
#     )

#     # ------------------------------------------------------------------
#     # 5. Success bonus (sparse, high value)
#     # ------------------------------------------------------------------
#     success = RewTerm(
#         func=mdp.threshold,
#         weight=10.0,
#         params={
#             "metric": mdp.relative_depth,
#             "threshold": 0.02,  # peg inserted ≥ 2 cm
#             "asset_cfg_a": SceneEntityCfg("peg"),
#             "asset_cfg_b": SceneEntityCfg("hole"),
#         },
#     )

#     # ------------------------------------------------------------------
#     # 6. Action regularization (stability)
#     # ------------------------------------------------------------------
#     action_penalty = RewTerm(
#         func=mdp.action_l2,
#         weight=-0.01,
#     )

#     # ------------------------------------------------------------------
#     # 7. Alive reward (neutral, placeholder)
#     # ------------------------------------------------------------------
#     alive = RewTerm(
#         func=mdp.is_alive,
#         weight=0.0,
#     )

@configclass
class PegInsertEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the lifting environment."""

    # Scene settings
    scene: PegInsertSceneCfg = PegInsertSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    #commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    #curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 5.0
        # simulation settings
        self.sim.dt = 0.01  # 100Hz
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625