"""
Environment wrappers for training a DQN agent on NES Tetris via
nes-py / gym-tetris.

These wrappers are plain duck-typed classes (they do NOT subclass
gym.Wrapper or gymnasium.Wrapper) on purpose: gym-tetris/nes-py releases
have shipped with both the old 4-tuple gym API (obs, reward, done, info)
and the newer 5-tuple gymnasium API (obs, reward, terminated, truncated,
info). Writing our own thin, explicit shim means this code keeps working
regardless of which one is installed, instead of silently breaking.
"""

import numpy as np
import cv2

import board_reader


def _normalize_reset(result):
    """Return (obs, info) regardless of gym/gymnasium reset() signature."""
    if isinstance(result, tuple) and len(result) == 2:
        obs, info = result
        return obs, info
    return result, {}


def _normalize_step(result):
    """Return (obs, reward, terminated, truncated, info) regardless of
    gym/gymnasium step() signature."""
    if len(result) == 5:
        return result
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, done, False, info
    raise ValueError(f"Unexpected step() return with {len(result)} elements")


class GymCompatEnv:
    """Wraps a raw gym-tetris env (after JoypadSpace) and normalizes its
    step/reset API. Everything downstream of this wrapper can assume the
    5-tuple gymnasium-style step() and (obs, info) reset()."""

    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space

    def reset(self, **kwargs):
        return _normalize_reset(self.env.reset(**kwargs))

    def step(self, action):
        return _normalize_step(self.env.step(action))

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    @property
    def unwrapped(self):
        u = self.env
        while hasattr(u, "env"):
            u = u.env
        return u


class TetrisRewardWrapper:
    """Reshapes the sparse score-only signal into something denser:

        reward = w_score  * (score_delta)
                + w_lines * (lines_delta)
                - w_height* max(0, height_delta)
                - w_holes * max(0, holes_delta)
                - w_bumpiness * max(0, bumpiness_delta)
                + game_over_penalty (if the episode ends)

    score/lines/height come from gym_tetris's info dict. holes and
    bumpiness are computed from the actual playfield grid read straight
    out of NES RAM (see board_reader.py) -- these give much denser,
    more directly "what does a good board look like" signal than height
    alone, since two boards with the same height can be very different
    (flat and clean vs. jagged and full of holes).
    """

    def __init__(
        self,
        env,
        w_score=0.001,
        w_lines=1.0,
        w_height=0.5,
        w_holes=0.05,
        w_bumpiness=0.02,
        game_over_penalty=5.0,
        strategy_mode="clean",
        strategy_bias=0.15,
    ):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.w_score = w_score
        self.w_lines = w_lines
        self.w_height = w_height
        self.w_holes = w_holes
        self.w_bumpiness = w_bumpiness
        self.game_over_penalty = game_over_penalty
        self.strategy_mode = strategy_mode
        self.strategy_bias = strategy_bias
        self._prev_score = 0
        self._prev_lines = 0
        self._prev_height = 0
        self._prev_holes = 0
        self._prev_bumpiness = 0
        self._prev_strategy_potential = 0.0

    def _strategy_potential(self, metrics):
        """Score board quality for a dense, configurable learning hint.

        ``clean`` favors low, flat, hole-free boards. ``tetris`` uses the
        same safety signal but also favors a *capped* four-cell right well,
        inspired by placement bots that switch between cleaning and building
        for a Tetris. The DQN still selects every input action itself.
        """
        if self.strategy_mode == "none":
            return 0.0

        quality = (
            -0.08 * metrics["aggregate_height"]
            -1.00 * metrics["holes"]
            -0.12 * metrics["bumpiness"]
            -0.20 * metrics["max_height"]
        )
        if self.strategy_mode == "tetris":
            quality += 0.35 * metrics["tetris_well_score"]
        return quality

    def _read_board_metrics(self):
        ram = self.unwrapped.ram
        return board_reader.board_metrics(ram)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_score = info.get("score", 0)
        self._prev_lines = info.get("number_of_lines", 0)
        self._prev_height = info.get("board_height", 0)
        metrics = self._read_board_metrics()
        self._prev_holes = metrics["holes"]
        self._prev_bumpiness = metrics["bumpiness"]
        self._prev_strategy_potential = self._strategy_potential(metrics)
        return obs, info

    def step(self, action):
        obs, _raw_reward, terminated, truncated, info = self.env.step(action)

        score = info.get("score", self._prev_score)
        lines = info.get("number_of_lines", self._prev_lines)
        height = info.get("board_height", self._prev_height)
        metrics = self._read_board_metrics()
        holes = metrics["holes"]
        bumps = metrics["bumpiness"]
        strategy_potential = self._strategy_potential(metrics)

        score_delta = score - self._prev_score
        lines_delta = lines - self._prev_lines
        height_delta = height - self._prev_height
        holes_delta = holes - self._prev_holes
        bumps_delta = bumps - self._prev_bumpiness

        reward = (
            self.w_score * score_delta
            + self.w_lines * lines_delta
            - self.w_height * max(0, height_delta)
            - self.w_holes * max(0, holes_delta)
            - self.w_bumpiness * max(0, bumps_delta)
        )
        # Unlike one-sided increase penalties, this gives immediate credit
        # for repairing holes, lowering the stack, and flattening the board.
        # Do not shape terminal frames: the explicit game-over penalty should
        # remain the unambiguous signal for losing.
        if not (terminated or truncated):
            reward += self.strategy_bias * (strategy_potential - self._prev_strategy_potential)
        if terminated or truncated:
            reward -= self.game_over_penalty

        self._prev_score = score
        self._prev_lines = lines
        self._prev_height = height
        self._prev_holes = holes
        self._prev_bumpiness = bumps
        self._prev_strategy_potential = strategy_potential

        return obs, reward, terminated, truncated, info

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    @property
    def unwrapped(self):
        u = self.env
        while hasattr(u, "env"):
            u = u.env
        return u


class MaxAndSkipEnv:
    """Repeats the chosen action for `skip` frames and returns the
    pixel-wise max of the last two raw frames (guards against any
    single-frame sprite flicker), summing reward across the skip."""

    def __init__(self, env, skip=4):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.skip = skip
        self._obs_buffer = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs_buffer = np.zeros((2, *obs.shape), dtype=obs.dtype)
        return obs, info

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        info = {}
        obs = None
        for i in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if i == self.skip - 2:
                self._obs_buffer[0] = obs
            if i == self.skip - 1:
                self._obs_buffer[1] = obs
            total_reward += reward
            if terminated or truncated:
                break
        max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, terminated, truncated, info

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    @property
    def unwrapped(self):
        u = self.env
        while hasattr(u, "env"):
            u = u.env
        return u


class WarpFrame:
    """Converts the RGB NES frame to a single-channel 84x84 uint8 frame.

    Also caches the last raw color frame and renders it with OpenCV
    instead of delegating to nes-py's built-in pyglet-based viewer --
    pyglet has known compatibility problems on some Windows/Python
    combinations (COM/ctypes crashes), and cv2.imshow needs nothing nes-py
    doesn't already depend on."""

    def __init__(self, env, width=84, height=84, scale=3):
        self.env = env
        self.action_space = env.action_space
        self.width = width
        self.height = height
        self.scale = scale
        self._window_name = "NES Tetris (training view)"
        self._last_color_frame = None

    def _warp(self, obs):
        self._last_color_frame = obs
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(
            gray, (self.width, self.height), interpolation=cv2.INTER_AREA
        )
        return resized.astype(np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._warp(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._warp(obs), reward, terminated, truncated, info

    def render(self, *args, **kwargs):
        if self._last_color_frame is None:
            return
        bgr = cv2.cvtColor(self._last_color_frame, cv2.COLOR_RGB2BGR)
        if self.scale != 1:
            bgr = cv2.resize(
                bgr,
                (bgr.shape[1] * self.scale, bgr.shape[0] * self.scale),
                interpolation=cv2.INTER_NEAREST,
            )
        cv2.imshow(self._window_name, bgr)
        cv2.waitKey(1)

    def close(self):
        try:
            cv2.destroyWindow(self._window_name)
        except cv2.error:
            pass
        return self.env.close()

    @property
    def unwrapped(self):
        u = self.env
        while hasattr(u, "env"):
            u = u.env
        return u


def make_env(
    rom_path,
    render_mode=None,
    skip=4,
    w_score=0.001,
    w_lines=1.0,
    w_height=0.5,
    w_holes=0.05,
    w_bumpiness=0.02,
    game_over_penalty=5.0,
    strategy_mode="clean",
    strategy_bias=0.15,
):
    """Builds the full NES Tetris training environment.

    `rom_path` must point to a legally-obtained NES Tetris ROM (iNES
    .nes file) that you provide yourself; no ROM is bundled here.

    The reward-shaping weights are exposed here (rather than only as
    TetrisRewardWrapper defaults) so different agents/configs can use
    different reward shaping -- see train.py's --w-score/--w-lines/
    --w-height/--w-holes/--w-bumpiness/--game-over-penalty flags.

    NOTE ON ROM WIRING: how you point gym-tetris at your ROM has varied
    across releases of the package. This tries the most common option
    (passing rom_path straight to gym_tetris.make) and falls back to the
    plain env id if that signature isn't accepted -- check the version
    you installed (`pip show gym-tetris`) if both fail; some versions
    read the ROM path from an environment variable or a fixed config
    location instead of a make() kwarg.
    """
    import gym_tetris
    from gym_tetris.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    try:
        env = gym_tetris.make(
            "TetrisA-v0", rom_path=rom_path, render_mode=render_mode
        )
    except TypeError:
        env = gym_tetris.make("TetrisA-v0", render_mode=render_mode)

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = GymCompatEnv(env)
    env = TetrisRewardWrapper(
        env,
        w_score=w_score,
        w_lines=w_lines,
        w_height=w_height,
        w_holes=w_holes,
        w_bumpiness=w_bumpiness,
        game_over_penalty=game_over_penalty,
        strategy_mode=strategy_mode,
        strategy_bias=strategy_bias,
    )
    env = MaxAndSkipEnv(env, skip=skip)
    env = WarpFrame(env)
    return env
