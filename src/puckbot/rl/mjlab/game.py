"""The game task in mjlab: our policy plays against a scripted opponent.

    opponent   each world draws one skill per episode from `game.opponents` (train.json); with one
               paddle there is no opponent
    start      a shooter opponent gets the puck on its half (we defend); the goalie, or no opponent,
               leaves the puck on our half (we attack); our paddle starts at home (events.py)
    reward     +1 scored, -1 conceded, and small in-between rewards (weights in train.json `game`):
                 touch       our paddle touches the puck on our half
                 hit speed   puck speed just after our hit, unless it heads back toward our end (capped)
                 on target   after our hit the puck's path (at most one side-rail bounce) enters their goal
                 block       their shot was heading into our goal; after our hit it no longer is
                 stall       the puck sat on our half for `stall_seconds` (penalty; repeats)
               Touch, hit speed, on target and block pay once per visit of the puck to our half, judged
               HIT_CHECK_TICKS after the hit (the puck has left the paddle by then).
    ends       a goal either way, or `episode_seconds`

Physics: 0.5 ms ticks (rail bounces need it), 40 per control tick = 50 Hz, Euler integrator like the
CPU sim. PPO: mjlab / RSL-RL defaults (only the run length, name and logger are ours).

Usage:
    env_cfg = game_env_cfg(num_envs=4096)
    runner_cfg = game_ppo_cfg()
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import last_action, reset_scene_to_default, time_out
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from puckbot.rl.mjlab.actions import OpponentActionCfg, PaddleActionCfg
from puckbot.rl.mjlab.events import start_episode
from puckbot.rl.mjlab.observations import OwnPaddle, camera_frames
from puckbot.rl.mjlab.scene import TOUCH_SENSOR, TableFacts, make_scene_cfg
from puckbot.rl.mjlab.state import TableState, goal_flags
from puckbot.rl.sim.layout import Layout
from puckbot.rl.sim.skills import fold_into_table
from puckbot.rl.train.settings import GameSettings, load_train_settings

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

HIT_CHECK_TICKS = 3  # judge a hit this many control ticks (60 ms) after it, once the puck is free


# ── Judge: one place that works out what happened this tick ───────────────────


class GameJudge:
    """Everything the rewards and terminations need, worked out once per control tick.

    Our paddle is paddle 0 and defends -x; one puck (puck 0).
    """

    def __init__(self, env: ManagerBasedRlEnv, facts: TableFacts):
        if facts.n_pucks != 1:
            raise ValueError("the game rewards assume one puck")
        self.facts, self.game = facts, load_train_settings().game
        self.state = TableState(env, facts)
        self.touch_sensor = env.scene[TOUCH_SENSOR.format(paddle=0, puck=0)]
        n, dev = env.num_envs, env.device
        self.paid = torch.zeros(n, dtype=torch.bool, device=dev)  # hit rewards already paid this visit
        self.countdown = torch.full((n,), -1, dtype=torch.long, device=dev)  # ticks until a hit is judged
        self.threat_at_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stall_ticks = torch.zeros(n, dtype=torch.long, device=dev)
        self.stall_limit = round(self.game.stall_seconds / env.step_dt)
        self.last_step = -1

    def update(self, env: ManagerBasedRlEnv) -> GameJudge:
        if self.last_step == env.common_step_counter:
            return self
        self.last_step = env.common_step_counter
        snap = self.state.read()
        pos, vel = snap.puck_pos[:, 0], snap.puck_vel[:, 0]
        zeros = torch.zeros_like(pos[:, 0])

        new = env.episode_length_buf <= 1  # first tick of an episode: forget the last one
        self.paid[new], self.countdown[new], self.stall_ticks[new] = False, -1, 0

        self.scored, self.conceded = goal_flags(snap.puck_pos, self.facts)
        ours = pos[:, 0] < 0
        self.paid &= ours  # a new visit to our half starts unpaid
        threat = heading_into_goal(pos, vel, -1, self.facts)

        # a touch starts a hit: pay the touch now, judge speed / aim / block a moment later
        force = self.touch_sensor.data.force_history  # (envs, contacts, physics ticks, 3)
        touched = (force.norm(dim=-1) > 0).flatten(1).any(dim=1)
        hit = touched & ours & ~self.paid
        self.touch = hit.float()
        self.paid |= hit
        self.countdown[hit] = HIT_CHECK_TICKS
        self.threat_at_hit[hit] = threat[hit]

        due = self.countdown == 0
        self.countdown[self.countdown >= 0] -= 1
        speed = vel.norm(dim=-1).clamp(max=self.game.hit_speed_cap_mps)
        self.hit_speed = torch.where(due & (vel[:, 0] >= 0), speed, zeros)
        self.on_target = (due & heading_into_goal(pos, vel, +1, self.facts)).float()
        self.block = (due & self.threat_at_hit & ~threat).float()

        self.stall_ticks = torch.where(ours, self.stall_ticks + 1, torch.zeros_like(self.stall_ticks))
        self.stall = (self.stall_ticks >= self.stall_limit).float()
        self.stall_ticks[self.stall_ticks >= self.stall_limit] = 0
        return self


def heading_into_goal(pos: torch.Tensor, vel: torch.Tensor, end: int, facts: TableFacts) -> torch.Tensor:
    """(envs,) bool: moving toward the goal at x = end * rail_x and arriving inside the goal mouth after
    at most one side-rail bounce (the skills' bounce model, sim/skills.py). Ignores slow-down."""
    g = facts.geometry
    toward = vel[:, 0] * end > 1e-3
    t = (end * g.rail_x - pos[:, 0]) / torch.where(toward, vel[:, 0], torch.ones_like(vel[:, 0]))
    y, bounces = fold_into_table(pos[:, 1] + vel[:, 1] * t, g.puck_limit_y)
    return toward & (bounces <= 1) & (y.abs() < g.goal_half_width)


def _judge(env: ManagerBasedRlEnv, facts: TableFacts) -> GameJudge:
    if not hasattr(env, "_game_judge"):
        env._game_judge = GameJudge(env, facts)
    return env._game_judge.update(env)


def _term(name: str):
    def term(env, facts: TableFacts) -> torch.Tensor:
        return getattr(_judge(env, facts), name)

    term.__name__ = name
    return term


scored, conceded = _term("scored"), _term("conceded")
touch, hit_speed, on_target, block, stall = (_term(k) for k in ("touch", "hit_speed", "on_target", "block", "stall"))


# ── Env and PPO config ────────────────────────────────────────────────────────


def game_env_cfg(num_envs: int = 4096, play: bool = False) -> ManagerBasedRlEnvCfg:
    settings = load_train_settings()
    game: GameSettings = settings.game
    if (game.paddles > 1) != bool(game.opponents):
        raise ValueError("name opponents exactly when there is more than one paddle")
    facts = TableFacts.load(Layout.of(game.paddles, game.pucks))
    f = {"facts": facts}

    actions = {"paddle": PaddleActionCfg(facts=facts)}
    if game.paddles > 1:
        actions["opponent"] = OpponentActionCfg(facts=facts, skills=tuple(game.opponents))

    policy_terms = {
        "camera": ObservationTermCfg(
            func=camera_frames, params={**f, "noise_m": settings.camera.puck_noise_m}
        ),
        "own_paddle": ObservationTermCfg(func=OwnPaddle, params=f),
        "last_action": ObservationTermCfg(func=last_action, params={"action_name": "paddle"}),
    }
    return ManagerBasedRlEnvCfg(
        scene=make_scene_cfg(facts, num_envs, settings.camera),
        sim=SimulationCfg(
            nconmax=32, njmax=128, mujoco=MujocoCfg(timestep=facts.physics_dt, integrator="euler")
        ),
        decimation=facts.decimation,
        episode_length_s=game.episode_seconds if not play else 1e9,
        scale_rewards_by_dt=False,  # our rewards are per event, not per second
        observations={
            "actor": ObservationGroupCfg(policy_terms, enable_corruption=not play),
            "critic": ObservationGroupCfg(dict(policy_terms)),
        },
        actions=actions,
        events={  # order matters: everything back to its start (paddles home), then the episode's start
            "reset_scene": EventTermCfg(func=reset_scene_to_default, mode="reset"),
            "start_episode": EventTermCfg(func=start_episode, mode="reset", params=f),
        },
        rewards={
            "scored": RewardTermCfg(func=scored, weight=game.scored_reward, params=f),
            "conceded": RewardTermCfg(func=conceded, weight=game.conceded_reward, params=f),
            "touch": RewardTermCfg(func=touch, weight=game.touch_reward, params=f),
            "hit_speed": RewardTermCfg(func=hit_speed, weight=game.hit_speed_reward_per_mps, params=f),
            "on_target": RewardTermCfg(func=on_target, weight=game.on_target_reward, params=f),
            "block": RewardTermCfg(func=block, weight=game.block_reward, params=f),
            "stall": RewardTermCfg(func=stall, weight=game.stall_penalty, params=f),
        },
        terminations={
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
            "scored": TerminationTermCfg(func=scored, params=f),
            "conceded": TerminationTermCfg(func=conceded, params=f),
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(0.0, 0.0, 0.74),
            distance=2.2,
            elevation=-90.0,
            azimuth=90.0,
            width=640,
            height=360,
            max_extra_envs=0,  # every world sits on the same spot: extra ones would draw on top of world 0
        ),
    )


def game_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    """mjlab / RSL-RL PPO defaults; only the run length, name and logger are ours."""
    return RslRlOnPolicyRunnerCfg(experiment_name="puckbot_game", max_iterations=1500, logger="tensorboard")
