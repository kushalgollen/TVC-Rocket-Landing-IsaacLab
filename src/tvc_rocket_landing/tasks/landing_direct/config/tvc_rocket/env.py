from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from .env_cfg import TvcRocketEnvCfg


class TvcRocketEnv(DirectRLEnv):
    """3D Thrust-Vector-Controlled (TVC) rocket landing environment."""

    cfg: TvcRocketEnvCfg

    def __init__(self, cfg: TvcRocketEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.rocket: RigidObject = self.scene["rocket"]

        self.actions = torch.zeros((self.num_envs, 3), device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)

        # Stato filtrato degli attuatori: [thrust (N), gimbal_x (rad), gimbal_y (rad)]
        self.actuator_state = torch.zeros((self.num_envs, 3), device=self.device)
        self.alpha = self.step_dt / (self.cfg.actuator_tau + self.step_dt)

        self.prev_dist = torch.zeros(self.num_envs, device=self.device)
        self.prev_lin_vel = torch.zeros((self.num_envs, 3), device=self.device)
        self.landed_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        self.wind_force = torch.zeros((self.num_envs, 3), device=self.device)

        # Marker visivi per la fiamma dinamica: getto esterno + nucleo interno incandescente
        outer_flame_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/EngineFlameOuter",
            markers={
                "outer": sim_utils.ConeCfg(
                    radius=0.075,
                    height=1.0,
                    axis="Z",
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.35, 0.02),
                        emissive_color=(1.0, 0.28, 0.02),
                    ),
                )
            },
        )
        inner_flame_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/EngineFlameInner",
            markers={
                "inner": sim_utils.ConeCfg(
                    radius=0.082,
                    height=1.0,
                    axis="Z",
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.95, 0.70),
                        emissive_color=(1.0, 0.90, 0.55),
                    ),
                )
            },
        )
        self.flame_outer = VisualizationMarkers(outer_flame_cfg)
        self.flame_inner = VisualizationMarkers(inner_flame_cfg)
        self._nozzle_offset = torch.tensor([0.0, 0.0, -0.90], device=self.device).repeat(self.num_envs, 1)
        self._unit_z = torch.tensor([0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_lin_vel = self.rocket.data.root_lin_vel_w.torch.clone()

        self.prev_actions = self.actions.clone()
        self.actions = torch.clamp(actions, -1.0, 1.0)

        # Mappa azioni [-1, 1] -> target fisici
        target_thrust = (self.actions[:, 0] + 1.0) * 0.5 * self.cfg.max_thrust
        target_gx = self.actions[:, 1] * self.cfg.max_gimbal_rad
        target_gy = self.actions[:, 2] * self.cfg.max_gimbal_rad
        targets = torch.stack([target_thrust, target_gx, target_gy], dim=-1)

        # Filtro passa-basso del primo ordine (dinamica attuatori)
        self.actuator_state += self.alpha * (targets - self.actuator_state)

    def _apply_action(self) -> None:
        T = self.actuator_state[:, 0]
        gx = self.actuator_state[:, 1]
        gy = self.actuator_state[:, 2]

        # Forza nel body frame del razzo
        fx = T * torch.sin(gy)
        fy = -T * torch.sin(gx) * torch.cos(gy)
        fz = T * torch.cos(gx) * torch.cos(gy)
        forces = torch.stack([fx, fy, fz], dim=-1)  # (N, 3)

        # Vento laterale + raffica istantanea con strato limite vicino al suolo
        alt = torch.clamp(self.rocket.data.root_pos_w.torch[:, 2] - self.scene.env_origins[:, 2] - 1.0, min=0.0)
        wind_scale = torch.clamp(alt / 3.0, min=0.0, max=1.0).unsqueeze(-1)

        gust = torch.empty_like(self.wind_force).uniform_(-3.0, 3.0)
        gust[:, 2] = 0.0
        wind_w = (self.wind_force + gust) * wind_scale
        wind_b = quat_apply_inverse(self.rocket.data.root_quat_w.torch, wind_w)
        forces = (forces + wind_b).unsqueeze(1)  # (N, 1, 3)

        # Coppia: r_nozzle = (0, 0, -L) x F_b + leggero smorzamento sul roll
        L = self.cfg.nozzle_arm
        tx = L * fy
        ty = -L * fx
        tz = -0.2 * self.rocket.data.root_ang_vel_b.torch[:, 2]
        torques = torch.stack([tx, ty, tz], dim=-1).unsqueeze(1)  # (N, 1, 3)

        self.rocket.set_external_force_and_torque(forces=forces, torques=torques, is_global=False)

        # Aggiorna la fiamma visiva del motore
        self._update_flame_markers(T / self.cfg.max_thrust, gx, gy)

    def _update_flame_markers(self, throttle: torch.Tensor, gimbal_x: torch.Tensor, gimbal_y: torch.Tensor) -> None:
        t_clamped = torch.clamp(throttle, 0.0, 1.0)
        active = (t_clamped > 0.02).float()

        # Leggero flicker ad alta frequenza per rendere vivo il getto
        flicker = torch.empty_like(t_clamped).uniform_(0.92, 1.08)
        outer_len = t_clamped * 1.8 * flicker
        inner_len = t_clamped * 0.75 * flicker

        # Orientamento locale: ribalta il cono verso -Z (+pi su X) e applica il gimbal
        roll = torch.pi + gimbal_x
        pitch = gimbal_y
        yaw = torch.zeros_like(roll)
        q_local = quat_from_euler_xyz(roll, pitch, yaw)

        root_pos_w = self.rocket.data.root_pos_w.torch
        root_quat_w = self.rocket.data.root_quat_w.torch
        q_world = quat_mul(root_quat_w, q_local)

        nozzle_pos_w = root_pos_w + quat_apply(root_quat_w, self._nozzle_offset)
        flame_dir_w = quat_apply(q_world, self._unit_z)

        # Posizioni e scale: getto esterno arancione
        outer_pos_w = nozzle_pos_w + 0.5 * outer_len.unsqueeze(-1) * flame_dir_w
        outer_rad = active * (0.65 + 0.45 * t_clamped)
        outer_scales = torch.stack([outer_rad, outer_rad, outer_len * active], dim=-1)

        # Posizioni e scale: nucleo interno giallo-bianco (leggermente avanzato di 0.02 m per evitare Z-fighting)
        inner_pos_w = nozzle_pos_w + (0.5 * inner_len).unsqueeze(-1) * flame_dir_w
        inner_rad = active * (0.55 + 0.45 * t_clamped)
        inner_scales = torch.stack([inner_rad, inner_rad, inner_len * active], dim=-1)

        self.flame_outer.visualize(translations=outer_pos_w, orientations=q_world, scales=outer_scales)
        self.flame_inner.visualize(translations=inner_pos_w, orientations=q_world, scales=inner_scales)

    def _get_observations(self) -> dict:
        rel_pos = self.rocket.data.root_pos_w.torch - self.scene.env_origins
        lin_vel = self.rocket.data.root_lin_vel_w.torch
        proj_grav = self.rocket.data.projected_gravity_b.torch
        ang_vel = self.rocket.data.root_ang_vel_b.torch

        act_norm = torch.stack(
            [
                self.actuator_state[:, 0] / self.cfg.max_thrust,
                self.actuator_state[:, 1] / self.cfg.max_gimbal_rad,
                self.actuator_state[:, 2] / self.cfg.max_gimbal_rad,
            ],
            dim=-1,
        )

        obs = torch.cat(
            [
                rel_pos / 50.0,
                lin_vel / 20.0,
                proj_grav,
                ang_vel / 5.0,
                act_norm,
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        rel_pos = self.rocket.data.root_pos_w.torch - self.scene.env_origins
        lin_vel = self.rocket.data.root_lin_vel_w.torch
        proj_grav = self.rocket.data.projected_gravity_b.torch
        ang_vel = self.rocket.data.root_ang_vel_b.torch

        alt = torch.clamp(rel_pos[:, 2] - 1.0, min=0.0)
        xy_dist = torch.norm(rel_pos[:, :2], dim=-1)
        speed = torch.norm(lin_vel, dim=-1)
        impact_speed = torch.maximum(speed, torch.norm(self.prev_lin_vel, dim=-1))
        upright = -proj_grav[:, 2]

        # 1. Progresso verso il pad
        target_pos = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        curr_dist = torch.norm(rel_pos - target_pos, dim=-1)
        rew_progress = 1.0 * (self.prev_dist - curr_dist)
        self.prev_dist = curr_dist.clone()

        # 2. Guida 3D + corridoio di frenata forte sotto i 5 m
        target_vxy = torch.clamp(-0.5 * rel_pos[:, :2], min=-5.0, max=5.0)
        target_vz = -torch.clamp(0.35 * alt + 0.2, min=0.2, max=12.0)
        target_vel = torch.cat([target_vxy, target_vz.unsqueeze(-1)], dim=-1)
        vel_err = torch.norm(lin_vel - target_vel, dim=-1)

        vel_weight = torch.where(alt < 5.0, 0.40, torch.where(alt < 10.0, 0.15, 0.05))
        rew_vel = -vel_weight * vel_err

        # Bonus positivo per tracking preciso nella fase finale + muro di velocità sotto i 4 m
        rew_brake_track = 0.8 * (alt < 10.0).float() * torch.exp(-1.0 * vel_err)
        too_fast_low = (alt < 4.0).float() * torch.clamp(speed - 1.2, min=0.0)
        rew_low_speed = -2.0 * (too_fast_low ** 2)

        # 3. Stabilità e smorzamento (nessuna penalità tempo sotto i 5 m)
        rew_upright = -0.5 * (1.0 - upright)
        rew_ang_vel = -0.05 * torch.sum(ang_vel**2, dim=-1)
        rew_smooth = -0.05 * torch.sum((self.actions - self.prev_actions) ** 2, dim=-1)
        rew_time = torch.where(alt < 5.0, 0.0, -0.03)

        # 4. Gestione contatto al suolo: resta fermo 1 secondo (50 step) sotto 1.5 m/s
        on_ground = alt < 0.15
        is_soft = on_ground & (impact_speed < 1.5) & (upright > 0.94)
        self.landed_steps = torch.where(is_soft, self.landed_steps + 1, torch.zeros_like(self.landed_steps))

        # Piccolo premio per stare fermo e spegnere il motore sul pad
        rew_stay = 1.0 * is_soft.float() - 0.5 * (self.actuator_state[:, 0] / self.cfg.max_thrust) * is_soft.float()

        # Bonus finale completato dopo 1 secondo fermo sul pad
        completed_landing = self.landed_steps >= 50
        landing_quality = torch.exp(-0.5 * xy_dist) * upright
        rew_touchdown = 150.0 * landing_quality * completed_landing.float()

        # 5. Crash (impatto duro >= 1.5 m/s, ribaltamento o fuori mappa)
        hard_crash = (on_ground & (impact_speed >= 1.5)) | (upright < 0.3) | (xy_dist > 25.0)
        rew_crash = -80.0 * hard_crash.float()

        return (
            rew_progress
            + rew_vel
            + rew_brake_track
            + rew_low_speed
            + rew_upright
            + rew_ang_vel
            + rew_smooth
            + rew_time
            + rew_stay
            + rew_touchdown
            + rew_crash
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        rel_pos = self.rocket.data.root_pos_w.torch - self.scene.env_origins
        lin_vel = self.rocket.data.root_lin_vel_w.torch
        alt = rel_pos[:, 2] - 1.0
        upright = -self.rocket.data.projected_gravity_b.torch[:, 2]
        xy_dist = torch.norm(rel_pos[:, :2], dim=-1)
        impact_speed = torch.maximum(torch.norm(lin_vel, dim=-1), torch.norm(self.prev_lin_vel, dim=-1))

        hard_crash = ((alt < 0.15) & (impact_speed >= 1.5)) | (upright < 0.3) | (xy_dist > 25.0)
        completed_landing = self.landed_steps >= 50

        terminated = hard_crash | completed_landing
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.rocket._ALL_INDICES
        super()._reset_idx(env_ids)

        n = len(env_ids)
        default_root_pose = self.rocket.data.default_root_pose.torch[env_ids].clone()
        default_root_pose[:, :3] += self.scene.env_origins[env_ids]

        # Posizione iniziale randomizzata (offset XY +-8m, quota 40-55m)
        default_root_pose[:, 0] += torch.empty(n, device=self.device).uniform_(-8.0, 8.0)
        default_root_pose[:, 1] += torch.empty(n, device=self.device).uniform_(-8.0, 8.0)
        default_root_pose[:, 2] = self.scene.env_origins[env_ids, 2] + torch.empty(n, device=self.device).uniform_(40.0, 55.0)

        # Inclinazione iniziale randomizzata (+-15 gradi su roll e pitch)
        roll = torch.empty(n, device=self.device).uniform_(-0.26, 0.26)
        pitch = torch.empty(n, device=self.device).uniform_(-0.26, 0.26)
        yaw = torch.zeros(n, device=self.device)
        default_root_pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)

        # Velocità iniziale randomizzata (deriva laterale +-3 m/s, discesa 0..-5 m/s)
        default_root_vel = self.rocket.data.default_root_vel.torch[env_ids].clone()
        default_root_vel[:, 0] = torch.empty(n, device=self.device).uniform_(-3.0, 3.0)
        default_root_vel[:, 1] = torch.empty(n, device=self.device).uniform_(-3.0, 3.0)
        default_root_vel[:, 2] = torch.empty(n, device=self.device).uniform_(-5.0, 0.0)

        self.rocket.write_root_pose_to_sim_index(root_pose=default_root_pose, env_ids=env_ids)
        self.rocket.write_root_velocity_to_sim_index(root_velocity=default_root_vel, env_ids=env_ids)

        # Vento laterale costante per episodio (+-15 N su X e Y)
        self.wind_force[env_ids, 0] = torch.empty(n, device=self.device).uniform_(-15.0, 15.0)
        self.wind_force[env_ids, 1] = torch.empty(n, device=self.device).uniform_(-15.0, 15.0)
        self.wind_force[env_ids, 2] = 0.0

        self.actuator_state[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0

        rel_pos = default_root_pose[:, :3] - self.scene.env_origins[env_ids]
        target_pos = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self.prev_dist[env_ids] = torch.norm(rel_pos - target_pos, dim=-1)

        self.prev_lin_vel[env_ids] = default_root_vel[:, :3].clone()
        self.landed_steps[env_ids] = 0