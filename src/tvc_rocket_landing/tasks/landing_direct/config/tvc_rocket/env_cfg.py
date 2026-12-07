from __future__ import annotations

from pathlib import Path
import tvc_rocket_landing

_ASSETS_DIR = Path(tvc_rocket_landing.__file__).resolve().parent / "assets" / "data"

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, MJWarpSolverCfg, NewtonCfg
from isaaclab_tasks.utils import PresetCfg


@configclass
class TvcRocketPhysicsCfg(PresetCfg):
    """Physics presets (kit-less Newton)."""

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=32,
            nconmax=16,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
        ),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=True,
    )
    newton_kamino: NewtonCfg = NewtonCfg(
        solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True),
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class TvcRocketSceneCfg(InteractiveSceneCfg):
    """Scene configuration with Falcon 9 booster, landing pad, ground plane and light."""

    rocket: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Rocket",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(_ASSETS_DIR / "falcon9_booster.usda"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                linear_damping=0.05,
                angular_damping=0.05,
                max_depenetration_velocity=10.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 50.0)),
    )
    pad: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LandingPad",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(_ASSETS_DIR / "landing_pad.usda"),
            scale=(0.15, 0.15, 0.15),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.005)),
    )
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class TvcRocketEnvCfg(DirectRLEnvCfg):
    # Simulazione: fisica a 100 Hz, policy a 50 Hz (decimation = 2)
    decimation = 2
    episode_length_s = 15.0
    action_space = 3        # [throttle, gimbal_x, gimbal_y]
    observation_space = 15  # pos(3), vel(3), proj_grav(3), ang_vel(3), actuators(3)
    state_space = 0

    # Simulazione con backend Newton
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        physics=TvcRocketPhysicsCfg(),
    )

    # Scena
    scene: TvcRocketSceneCfg = TvcRocketSceneCfg(
        num_envs=2048,
        env_spacing=15.0,
        replicate_physics=True,
    )

    # Parametri fisici TVC
    max_thrust: float = 245.0        # ~2.5x il peso (10 kg * 9.81)
    max_gimbal_rad: float = 0.2618   # 15 gradi in radianti
    nozzle_arm: float = 1.0          # distanza CoM -> ugello
    actuator_tau: float = 0.05       # ritardo attuatori (50 ms)
    start_altitude: float = 50.0

    def __post_init__(self) -> None:
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(45.0, 0.0, 25.0))