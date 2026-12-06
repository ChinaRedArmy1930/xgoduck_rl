"""XgoDuck 头顶倒立旋转（Headstand Spin）强化学习任务配置。

新手导读：这份文件正好对应我们拆解的「5 块积木」：
  积木 1：物理身体与触觉传感器（全碰撞模型 + 头顶适中摩擦 + 头顶/非头顶触地检测）
  积木 2：开局倒立摆放（翻转 180° 倒立 + 自动贴地 + 微小随机扰动）
  积木 3：判负重开规则（歪过 55° / 身体或脚碰地 / 数值异常 → 立刻重开）
  积木 4：打分规则（倒立稳 + 头顶平贴 + 绕竖直轴 360° 旋转 + 动作丝滑）
  积木 5：强化学习算法配置（复用 XgoDuck 成熟的 PPO 与神经网络参数）

观测维度保持 61D（与走路/起身/前滚翻一致），可直接用 scripts/export.py 导出 ONNX。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_GETUP_COLLISION,
    XGODUCK_STANDUP_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.kick_ground_contact import (
    failure_event_cost,
    non_foot_ground_contact,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg
from mjlab_microduck.tasks.xgoduck_physics import (
    HEAD_BODIES,
    configure_xgoduck_physics,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

# ── 核心物理与动作常量（新手微调动作效果时，主要改这里） ──────────────────────

# 每局训练时长（秒）：稳稳倒立转满 8 秒算正常通关
EPISODE_LENGTH_S = 8.0

# 目标旋转角速度（rad/s）：3.0 rad/s ≈ 每 2 秒转一整圈（逆时针）
TARGET_SPIN_RATE = 3.0

# 倒立允许的最大倾斜角（度）：超过 55° 认为救不回来了，立刻重开省算力
MAX_INVERTED_TILT_DEG = 55.0

# XgoDuck 头部 jaw_soft 局部坐标系中「头顶朝外」的法向量（在 HOME 姿势下指向世界 +Z）
HEAD_TOP_AXIS = (0.0, 1.0, 0.0)

# 倒立时躯干中心离地目标高度（米）：已通过 MuJoCo 运动学实测标定（重心偏移仅 0.17 mm！）
HEADSTAND_TRUNK_Z = 0.118

# 头顶与地面的滑动摩擦系数（像戴了光滑的街舞头转帽：既能撑稳重心又能顺畅转圈）
HEAD_FRICTION_TRAIN_RANGE = (0.15, 0.40)
HEAD_FRICTION_PLAY = (0.25, 0.25)

# 倒立开局推荐的 14 舵机参考姿态（弧度，下标对应 0..13 舵机）：
#   0-4 : 左腿 (hip_yaw, hip_roll, hip_pitch, knee, ankle)
#   5-8 : 脖头 (neck_pitch, head_pitch, head_yaw, head_roll)
#   9-13: 右腿 (hip_yaw, hip_roll, hip_pitch, knee, ankle)
# 已由 MuJoCo 运动学扫描标定：平头顶接触面积 49mm×38mm，整机重心精准落在接触中心上方 0.17mm 处！
HEADSTAND_INIT_POSE: dict[int, float] = {
    0:  0.0,                 # left_hip_yaw
    1:  math.radians(18.0),  # left_hip_roll  (左腿外展成帅气 V 字，避免双脚互撞)
    2:  math.radians(-15.0), # left_hip_pitch (平衡前后重心)
    3:  0.0,                 # left_knee
    4:  0.0,                 # left_ankle
    5:  math.radians(40.0),  # neck_pitch     (标定值：把整机重心移到头顶正上方)
    6:  math.radians(50.0),  # head_pitch     (标定值：让平头顶近乎水平贴地)
    7:  0.0,                 # head_yaw
    8:  0.0,                 # head_roll
    9:  0.0,                 # right_hip_yaw
    10: math.radians(-18.0), # right_hip_roll (右腿外展成帅气 V 字)
    11: math.radians(15.0),  # right_hip_pitch
    12: 0.0,                 # right_knee
    13: 0.0,                 # right_ankle
}

_LEG_JOINTS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ═══════════════════════════════════════════════════════════════════════════════
# 辅助计算函数（给积木 2 / 3 / 4 使用）
# ═══════════════════════════════════════════════════════════════════════════════

def _inverted_cos_tilt(asset: Entity) -> torch.Tensor:
    """计算躯干倒立程度 cos_inv ∈ [-1, +1]。

    - 正常站立时 = -1.0
    - 横躺时     =  0.0
    - 完美倒立时 = +1.0
    """
    q = asset.data.root_link_quat_w
    cos_upright = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    return torch.nan_to_num(-cos_upright, nan=-1.0)


def _head_on_ground(env: ManagerBasedRlEnv, sensor_name: str = "head_ground_contact") -> torch.Tensor:
    """返回 0.0/1.0 浮点张量，表示头顶此刻是否正接触地面。"""
    found = env.scene.sensors[sensor_name].data.found
    return (found.view(found.shape[0], -1) > 0).any(dim=-1).float()


def _head_top_down_cos(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """计算平头顶法向量与「垂直向下 (-Z)」的点积 ∈ [-1, +1]。

    平头顶正正方方压在地板上时 ≈ +1.0；歪到下巴/嘴巴或侧面时变小甚至为负。
    """
    if not hasattr(env, "_headstand_head_body_id"):
        ids, _ = asset.find_bodies("jaw_soft")
        env._headstand_head_body_id = ids[0]
    q = asset.data.body_link_quat_w[:, env._headstand_head_body_id]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a, b, c = HEAD_TOP_AXIS
    axis_world_z = (
        2.0 * (x * z - w * y) * a
        + 2.0 * (y * z + w * x) * b
        + (1.0 - 2.0 * (x * x + y * y)) * c
    )
    return torch.nan_to_num(-axis_world_z, nan=0.0)


def _inverted_gate(cos_inv: torch.Tensor, lo: float = 0.5, hi: float = 0.9) -> torch.Tensor:
    """平滑门控系数 ∈ [0, 1]：歪超过 60°(cos=0.5) 归零，25°以内(cos≥0.9) 满分 1.0。"""
    return torch.clamp((cos_inv - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


# ── 积木 2：开局倒立摆放事件 ──────────────────────────────────────────────────

def reset_headstand_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    tilt_noise_rad: float = math.radians(5.0),
    joint_noise_std: float = 0.04,
    init_omega_z_range: tuple[float, float] = (0.5, 2.5),
    init_z: float = HEADSTAND_TRUNK_Z + 0.02,
) -> None:
    """把小鸭子翻转 180° 摆成头顶倒立姿势，并施加轻微随机扰动与初始旋转速度。"""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]

    # 随机朝向 + 翻 180° 倒立（roll = π）+ 微小倾斜扰动
    yaw = torch.rand(num, device=env.device) * 2.0 * np.pi - np.pi
    pitch = (torch.rand(num, device=env.device) * 2.0 - 1.0) * tilt_noise_rad
    roll = math.pi + (torch.rand(num, device=env.device) * 2.0 - 1.0) * tilt_noise_rad

    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    env.sim.data.qpos[env_ids, 2] = init_z
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qvel[env_ids, :6] = 0.0

    # 设置 14 个舵机到倒立初姿（只动舵机，不动 passive_* 齿轮间隙关节）
    servo_ids = microduck_mdp._servo_joint_ids(env, asset)
    for jnt_idx, angle in HEADSTAND_INIT_POSE.items():
        col = 7 + servo_ids[jnt_idx]
        env.sim.data.qpos[env_ids, col] = angle

    if joint_noise_std > 0.0:
        cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
        noise = torch.randn(num, len(cols), device=env.device) * joint_noise_std
        env.sim.data.qpos[env_ids.unsqueeze(1), cols.unsqueeze(0)] += noise

    # 早期给一点绕世界 +Z 轴的初转速帮它破冰；因为 roll≈π，body -Z ≈ world +Z，
    # 所以在 body 坐标系的 qvel[:, 5] 写负值对应世界坐标系逆时针 +Z 旋转。
    lo, hi = init_omega_z_range
    if hi > lo or lo != 0.0:
        omega_w_z = torch.rand(num, device=env.device) * (hi - lo) + lo
        env.sim.data.qvel[env_ids, 5] = -omega_w_z


# ── 积木 3：判负重开条件 ──────────────────────────────────────────────────────

def headstand_fell_over(
    env: ManagerBasedRlEnv,
    max_tilt_deg: float = MAX_INVERTED_TILT_DEG,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """倒立倾斜超过阈值（默认 55°）就判负重开。"""
    asset: Entity = env.scene[asset_cfg.name]
    cos_inv = _inverted_cos_tilt(asset)
    return cos_inv < math.cos(math.radians(max_tilt_deg))


def headstand_non_head_touch(
    env: ManagerBasedRlEnv,
    sensor_name: str = "non_head_ground_contact",
    grace_steps: int = 2,
) -> torch.Tensor:
    """除头顶以外的任何部位（躯干/腿/脚）碰地即判负，跳过开局前 2 帧防误判。"""
    touched = non_foot_ground_contact(env, sensor_name=sensor_name)
    return touched & (env.episode_length_buf > grace_steps)


# ── 积木 4：打分函数（Rewards） ───────────────────────────────────────────────

def headstand_inverted_upright(
    env: ManagerBasedRlEnv,
    std: float = 0.25,
    sensor_name: str = "head_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """地基分 1：头顶着地且躯干越接近 180° 笔直倒立，分越高（0..1）。"""
    asset: Entity = env.scene[asset_cfg.name]
    cos_inv = _inverted_cos_tilt(asset)
    head_on = _head_on_ground(env, sensor_name)
    err = 1.0 - cos_inv
    return torch.exp(-((err / std) ** 2)) * head_on


def headstand_head_flat(
    env: ManagerBasedRlEnv,
    std: float = 0.25,
    sensor_name: str = "head_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """地基分 2：鼓励用「平平的头顶」撑地，而不是用嘴尖或侧面顶地。"""
    asset: Entity = env.scene[asset_cfg.name]
    top_down = _head_top_down_cos(env, asset)
    head_on = _head_on_ground(env, sensor_name)
    err = torch.clamp(1.0 - top_down, min=0.0)
    return torch.exp(-((err / std) ** 2)) * head_on


def headstand_trunk_height(
    env: ManagerBasedRlEnv,
    target_height: float = HEADSTAND_TRUNK_Z,
    std: float = 0.03,
    sensor_name: str = "head_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """地基分 3：躯干保持在倒立伸展高度，不要缩着脖子塌下来。"""
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2]
    head_on = _head_on_ground(env, sensor_name)
    return torch.exp(-(((z - target_height) / std) ** 2)) * head_on


def headstand_spin_rate_track(
    env: ManagerBasedRlEnv,
    target_rate: float = TARGET_SPIN_RATE,
    std: float = 1.5,
    sensor_name: str = "head_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """主角分 1（高斯钟形曲线）：绕世界竖直轴 +Z 转速越接近 target_rate 分越高。

    通过门控（head_on × inverted_gate）确保只有「头顶撑地且稳稳倒立」时转圈才得分！
    """
    asset: Entity = env.scene[asset_cfg.name]
    omega_z = torch.nan_to_num(asset.data.root_link_ang_vel_w[:, 2], nan=0.0)
    cos_inv = _inverted_cos_tilt(asset)
    gate = _head_on_ground(env, sensor_name) * _inverted_gate(cos_inv)
    return torch.exp(-(((omega_z - target_rate) / std) ** 2)) * gate


def headstand_spin_bootstrap(
    env: ManagerBasedRlEnv,
    target_rate: float = TARGET_SPIN_RATE,
    sensor_name: str = "head_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """主角分 2（破冰引导）：哪怕转速还很慢，只要朝正确方向转就立刻给线性正反馈。"""
    asset: Entity = env.scene[asset_cfg.name]
    omega_z = torch.nan_to_num(asset.data.root_link_ang_vel_w[:, 2], nan=0.0)
    cos_inv = _inverted_cos_tilt(asset)
    gate = _head_on_ground(env, sensor_name) * _inverted_gate(cos_inv)
    return torch.clamp(omega_z / max(target_rate, 1e-3), -0.5, 1.0) * gate


def headstand_stay_in_place(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """定点惩罚：惩罚水平面漂移速度 vx² + vy²，让它像陀螺一样原地旋转。"""
    asset: Entity = env.scene[asset_cfg.name]
    v_xy = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, :2], nan=0.0)
    return torch.sum(v_xy ** 2, dim=-1)


def headstand_leg_pose_guide(
    env: ManagerBasedRlEnv,
    std: float = 0.8,
    sensor_name: str = "head_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """造型引导（轻权重）：双腿大致保持街舞 V 字姿势，std 很宽以保留腿部甩动借力的自由。"""
    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = microduck_mdp._servo_joint_ids(env, asset)
    q = asset.data.joint_pos
    sq_err = torch.zeros(env.num_envs, device=env.device)
    for jnt_idx in _LEG_JOINTS:
        target = HEADSTAND_INIT_POSE[jnt_idx]
        sq_err = sq_err + (q[:, servo_ids[jnt_idx]] - target) ** 2
    mean_sq = sq_err / len(_LEG_JOINTS)
    gate = _head_on_ground(env, sensor_name) * _inverted_gate(_inverted_cos_tilt(asset))
    return torch.exp(-mean_sq / (std ** 2)) * gate


# ═══════════════════════════════════════════════════════════════════════════════
# 拼装完整环境配置（组装 5 块积木）
# ═══════════════════════════════════════════════════════════════════════════════

def make_xgoduck_headstand_spin_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """构建 XgoDuck 头顶倒立旋转环境配置。"""

    # ── 积木 1：物理身体与传感器 ──────────────────────────────────────────────
    robot_cfg = deepcopy(XGODUCK_STANDUP_ROBOT_CFG)
    # 给平头顶开启滑动摩擦（condim=3），摩擦系数适中偏滑，模拟光滑头转帽
    robot_cfg.collisions = (
        replace(
            XGODUCK_GETUP_COLLISION,
            condim={
                r"^head_collision$": 3,
                r"^(left|right)_foot_collision$": 3,
                ".*_collision": 1,
            },
            priority={
                r"^head_collision$": 1,
                r"^(left|right)_foot_collision$": 1,
            },
            friction={
                r"^head_collision$": (0.25,),
                r"^(left|right)_foot_collision$": (1.0,),
            },
        ),
    )

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    head_ground_cfg = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(mode="body", pattern="jaw_soft", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    non_head_ground_cfg = ContactSensorCfg(
        name="non_head_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r".*_collision",
            entity="robot",
            exclude=(r"^head_collision$",),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
        track_air_time=True,
    )

    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": robot_cfg}
    cfg.scene.sensors = (
        feet_ground_cfg,
        self_collision_cfg,
        head_ground_cfg,
        non_head_ground_cfg,
    )
    cfg.viewer.body_name = "trunk_base"
    cfg.episode_length_s = EPISODE_LENGTH_S

    # 平地倒立单点接触只需少量接触/约束槽，大幅降低显存占用（兼容 Colab T4 15GB 显存）
    cfg.sim.nconmax = 50
    cfg.sim.njmax = 300
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── 积木 4：打分规则（先清空走路专属奖励，再装入倒立旋转奖励） ────────────
    cfg.rewards.clear()

    # ① 地基分：稳稳倒立 + 平头顶贴地 + 保持高度
    cfg.rewards["inverted_upright"] = RewardTermCfg(
        func=headstand_inverted_upright,
        weight=2.0,
        params={"std": 0.25, "sensor_name": head_ground_cfg.name},
    )
    cfg.rewards["head_top_flat"] = RewardTermCfg(
        func=headstand_head_flat,
        weight=1.5,
        params={"std": 0.25, "sensor_name": head_ground_cfg.name},
    )
    cfg.rewards["headstand_height"] = RewardTermCfg(
        func=headstand_trunk_height,
        weight=1.0,
        params={
            "target_height": HEADSTAND_TRUNK_Z,
            "std": 0.03,
            "sensor_name": head_ground_cfg.name,
        },
    )

    # ② 主角分：360° 街舞头转（权重显著高于地基分，逼它主动转起来，不苟活摆烂）
    cfg.rewards["headstand_spin_rate"] = RewardTermCfg(
        func=headstand_spin_rate_track,
        weight=6.0,
        params={
            "target_rate": TARGET_SPIN_RATE,
            "std": 1.5,
            "sensor_name": head_ground_cfg.name,
        },
    )
    cfg.rewards["headstand_spin_bootstrap"] = RewardTermCfg(
        func=headstand_spin_bootstrap,
        weight=1.0,
        params={
            "target_rate": TARGET_SPIN_RATE,
            "sensor_name": head_ground_cfg.name,
        },
    )

    # ③ 定点 + 造型 + 美颜滤镜（平滑、限位、不自撞、摔倒重罚）
    cfg.rewards["stay_in_place"] = RewardTermCfg(
        func=headstand_stay_in_place,
        weight=-2.0,
    )
    cfg.rewards["v_pose_legs"] = RewardTermCfg(
        func=headstand_leg_pose_guide,
        weight=0.8,
        params={"std": 0.8, "sensor_name": head_ground_cfg.name},
    )
    cfg.rewards["action_rate_l2"] = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-0.05,
    )
    cfg.rewards["dof_pos_limits"] = RewardTermCfg(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))},
    )
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-0.5,
        params={"sensor_name": self_collision_cfg.name},
    )
    cfg.rewards["failure"] = RewardTermCfg(
        func=failure_event_cost,
        weight=-10.0,
    )

    # ── 观测空间（保持与 XgoDuck 全家族一致的 61D 结构） ─────────────────────
    del cfg.observations["actor"].terms["base_lin_vel"]
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    for group in cfg.observations.values():
        for term in group.terms.values():
            if term.func.__name__ == "foot_contact_forces":
                term.func = microduck_mdp.foot_contact_forces_safe

    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )
    cfg.observations["actor"].terms["projected_gravity"] = deepcopy(
        cfg.observations["actor"].terms["projected_gravity"]
    )
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.04, n_max=0.04)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.02, n_max=0.02)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.005, n_max=0.005)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    # 指令槽留作零值占位（与 61D 观测兼容）
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (0.0, 0.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── 积木 3：判负重开规则 ──────────────────────────────────────────────────
    cfg.terminations.pop("fell_over", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact", "head_ground_contact")},
    )
    cfg.terminations["headstand_fell"] = TerminationTermCfg(
        func=headstand_fell_over,
        time_out=False,
        params={"max_tilt_deg": MAX_INVERTED_TILT_DEG},
    )
    cfg.terminations["non_head_ground_contact"] = TerminationTermCfg(
        func=headstand_non_head_touch,
        time_out=False,
        params={"sensor_name": non_head_ground_cfg.name, "grace_steps": 2},
    )

    # ── 积木 2：开局摆放与物理随机化事件 ──────────────────────────────────────
    cfg.events.pop("push_robot", None)
    cfg.events.pop("base_com", None)
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )
    # 头顶摩擦随机化（让小鸭子适应不同光滑程度的地板）
    cfg.events["head_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=("head_collision",)),
            "operation": "abs",
            "ranges": HEAD_FRICTION_PLAY if play else HEAD_FRICTION_TRAIN_RANGE,
            "distribution": "uniform",
            "axes": [0],
            "shared_random": True,
        },
    )

    # 倒立出生（在 reset_robot_joints 之后执行），紧接着自动精准贴地
    cfg.events["set_headstand_state"] = EventTermCfg(
        func=reset_headstand_state,
        mode="reset",
        params={
            "tilt_noise_rad": math.radians(2.0 if play else 5.0),
            "joint_noise_std": 0.0 if play else 0.04,
            "init_omega_z_range": (0.5, 0.5) if play else (0.5, 2.5),
            "init_z": HEADSTAND_TRUNK_Z + 0.02,
        },
    )
    cfg.events["ground_headstand_reset"] = EventTermCfg(
        func=microduck_mdp.reset_root_to_ground,
        mode="reset",
        params={"clearance": 0.0005},
    )

    # 轻量域随机化（为将来迁移到真机打基础）
    cfg.events["randomize_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "operation": "add",
            "ranges": (-0.003, 0.003),
        },
    )
    cfg.events["randomize_head_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODIES),
            "operation": "add",
            "ranges": (-0.002, 0.002),
        },
    )
    cfg.events["randomize_joint_friction"] = EventTermCfg(
        func=microduck_mdp.randomize_bam_friction,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.9, 1.1)},
    )

    # ── 平坦地面 ──────────────────────────────────────────────────────────────
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # ── 课程学习（先给初速度帮它破冰，练熟后逐步降到静止也能自己转起来） ─────
    cfg.curriculum.pop("terrain_levels", None)
    cfg.curriculum.pop("command_vel", None)
    if not play:
        cfg.curriculum["init_spin_curriculum"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={
                "event_name": "set_headstand_state",
                "param_stages": [
                    {"step": 0,         "params": {"init_omega_z_range": (0.5, 2.5)}},
                    {"step": 800 * 24,  "params": {"init_omega_z_range": (0.0, 1.5)}},
                    {"step": 1800 * 24, "params": {"init_omega_z_range": (0.0, 0.5)}},
                ],
            },
        )
        cfg.curriculum["action_rate_curriculum"] = CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0,         "weight": -0.05},
                    {"step": 1000 * 24, "weight": -0.15},
                    {"step": 2000 * 24, "weight": -0.25},
                ],
            },
        )

    # 应用 XgoDuck 统一的 HLS1910 舵机模型、5ms 物理步长和被动间隙关节处理
    return configure_xgoduck_physics(cfg)


# ── 积木 5：PPO 训练与神经网络配置 ───────────────────────────────────────────

XgoduckHeadstandSpinRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # 单向旋转是非对称动作，关闭左右镜像增强
        symmetry_cfg=None,
    ),
    logger="tensorboard",
    wandb_project="mjlab_microduck",
    experiment_name="xgoduck_headstand_spin",
    run_name="xgoduck_headstand_spin",
    upload_model=False,
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=3000,
)
