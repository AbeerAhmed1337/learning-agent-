"""Shared command-line handling of the game version (v1 / v2) for scripts.

    add_version_args(parser, default="v1")
    kwargs, info = resolve_env_kwargs(args)

kwargs go to every MazeEnv the script creates (MazeEnv(..., **kwargs)); info is the dict
{"version", "patrol_random_p", "coin_reward"} to write into the script's JSON output.
The version is resolved through game_config.env_kwargs(); --patrol-p / --coin-reward
override single values. Nothing is read from environment variables.
"""

from game_config import REWARDS, env_kwargs


def add_version_args(parser, default="v1"):
    group = parser.add_argument_group("game version")
    group.add_argument("--version", choices=("v1", "v2"), default=default,
                       help=f"game version (default {default}): v1 = original game; "
                            "v2 = coin reward 2.0 and patrol random-step probability 0.2")
    group.add_argument("--patrol-p", type=float, default=None,
                       help="override patrol_random_p of the chosen version")
    group.add_argument("--coin-reward", type=float, default=None,
                       help="override coin_reward of the chosen version")
    return group


def resolve_env_kwargs(args):
    """(kwargs for MazeEnv, info dict to log) from the parsed --version/--patrol-p/--coin-reward."""
    kwargs = env_kwargs(args.version)
    if args.patrol_p is not None:
        kwargs["patrol_random_p"] = args.patrol_p
    if args.coin_reward is not None:
        kwargs["coin_reward"] = args.coin_reward
    info = {"version": args.version,
            "patrol_random_p": float(kwargs.get("patrol_random_p", 0.0)),
            "coin_reward": float(kwargs.get("coin_reward", REWARDS["coin"]))}
    return kwargs, info
