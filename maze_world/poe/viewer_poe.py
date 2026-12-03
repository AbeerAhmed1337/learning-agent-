"""poe/viewer_poe.py - launcher that adds the PoE agents to the existing pygame viewer.

learning/watch_agent.py and learning/viewer_agents.py are NOT edited. This file imports them and
registers two extra agent names before the viewer's own main() runs:

  poe_wm           PoE world model with the experts batch03_plus_batch04 (the headline model)
  poe_wm_batch02   PoE world model with the old batch02 experts (for the old-vs-fixed chaser demo)

Settings equal the 10x10 final test (poe/evaluate_final10.py, which reads them from
poe/evaluate_fresh10.py):
  poe_wm           experts poe/experts/batch03_plus_batch04.py, fit
                   poe/results/batch03_plus_batch04_train_fit.json, alpha 0.05, beta 0.25,
                   alpha_c 0.05 (read from poe/results/phase1_batch03_plus_batch04_tuning.json and
                   asserted equal to these values)
  poe_wm_batch02   experts poe/experts/batch02.py, fit poe/results/step3_base_local_eval.json,
                   alpha, beta, alpha_c read from poe/results/step4_tuning.json ("chosen")
  mlp_planner_aug  the planner-augmented MLP world model uniform_ce_all_e30_game2_planner_aug, detector
                   "rule", reward head reward_done_v2_game2, parameters from
                   results/planner_params_game_world_model_planner_aug.json ("chosen"/"world_model")
  both PoE agents  guard samples 8, PoE sampling seed 0, planner tie-break seed 0, reward head
                   reward_done_v2_game2, the game's v2 environment settings

What the panel shows. The PLANNER scores sampled guard futures (K = 8 per action) exactly as in
the evaluation; nothing about the decision is changed. The prediction overlay and the "predicted
vs actual" rows show something different: for the CHOSEN action the most likely (MAP) cell of every
object, computed with poe.multistep_error.predict_cells, the rule of the multi-step rollout. They
are NOT a random sample. The player's cell is its MAP cell in both the planner and the overlay.

Run from maze_world/ (examples):
    python -m poe.viewer_poe --agent poe_wm --level 2 --seed 14021
    python -m poe.viewer_poe --agent poe_wm_batch02 --level 1 --seed 14058
Fresh10A is level 6 and Fresh10B is level 7 (poe/big_levels.py, poe/results/phase1_fresh10_zero_shot.json):
    python -m poe.viewer_poe --agent poe_wm --level 7 --seed 81023
Fresh20x2x2 is level 8 (20x20, two patrols and two chasers; rule reward because the learned
reward head is fixed to 10x10):
    python -m poe.viewer_poe --agent poe_wm_batch02 --level 8 --seed 83100
Challenge20x3x3 is level 9 (20x20, three patrols and three chasers):
    python -m poe.viewer_poe --agent poe_wm_batch02 --level 9 --seed 84100
Planner-augmented MLP (the "mlp_planner_aug" row of the result tables):
    python -m poe.viewer_poe --agent mlp_planner_aug --level 2 --seed 14021
Headless check, every agent on the registered cases (final 10x10 test and Fresh10), one table:
    python -m poe.viewer_poe --check-table
Headless reproducibility check against poe/results/phase1_final10_test.json (combined model):
    python -m poe.viewer_poe --check-final10 2:14021 0:14074 2:14016 1:14058
and against poe/results/phase1_fresh10_zero_shot.json:
    python -m poe.viewer_poe --check-fresh10 7:81023 6:81045
Everything else on the command line is passed to learning.watch_agent unchanged.
"""

import argparse
import json
import os
import re
import sys

from poe.big_levels import register

LEVEL_INDICES = register()      # must run before learning.planner / learning.watch_agent are imported
FRESH10 = {"Fresh10A": LEVEL_INDICES["Fresh10A"], "Fresh10B": LEVEL_INDICES["Fresh10B"]}   # 6 and 7
FRESH20 = LEVEL_INDICES["Fresh20x2x2"]
CHALLENGE20 = LEVEL_INDICES["Challenge20x3x3"]
VIEWER_LEVELS = (0, 1, 2, *sorted(FRESH10.values()), FRESH20, CHALLENGE20)

import learning.watch_agent as wa
from game_config import LEVELS
from learning.planner import CAUGHT, CONTINUE, EXIT, DepthOnePlanner, Step, WorldModelSimulator
from learning.viewer_agents import REWARD_HEAD, ViewedAgent, game_env_kwargs, guard_types_for_prediction
from poe.multistep_error import predict_cells
from poe.objects import level_map
from poe.simulator import (
    DEFAULT_GUARD_SAMPLES,
    PoEWorldSimulator,
    _map_cell,
    _observation_from_env,
    _predict_distribution,
)

POE_AGENTS = ("poe_wm", "poe_wm_batch02")
MLP_AGENT = "mlp_planner_aug"
NEW_AGENTS = POE_AGENTS + (MLP_AGENT,)
# Exactly as poe/evaluate_fresh10.py (used by poe/evaluate_final10.py) builds the MLP planner:
MLP_WORLD = "uniform_ce_all_e30_game2_planner_aug"
MLP_PARAMS_FILE = "results/planner_params_game_world_model_planner_aug.json"   # ["chosen"]["world_model"]
MLP_DETECTOR = "rule"
FINAL10_FILE = "poe/results/phase1_final10_test.json"
FRESH10_FILE = "poe/results/phase1_fresh10_zero_shot.json"
FROZEN_COMBINED = {"alpha": 0.05, "beta": 0.25, "alpha_c": 0.05}
SPECS = {
    "poe_wm": {
        "label": "PoE batch03+batch04",
        "experts": "poe/experts/batch03_plus_batch04.py",
        "fit_report": "poe/results/batch03_plus_batch04_train_fit.json",
        "params_file": "poe/results/phase1_batch03_plus_batch04_tuning.json",
        "result_key": "poe_batch03_plus_batch04",
    },
    "poe_wm_batch02": {
        "label": "PoE batch02 (old chaser)",
        "experts": "poe/experts/batch02.py",
        "fit_report": "poe/results/step3_base_local_eval.json",
        "params_file": "poe/results/step4_tuning.json",
        "result_key": "poe_batch02",
    },
}
GUARD_SAMPLES, SAMPLING_SEED = DEFAULT_GUARD_SAMPLES, 0       # 8 and 0, as in the final test


class PoEViewedAgent(ViewedAgent):
    """ViewedAgent for a PoE planner: switches the prediction overlay on (the base class does so
    only for a WorldModelSimulator) and replaces the shown prediction by the MAP cells."""

    def __init__(self, name, level, planner, info):
        super().__init__(name, None, level, planner=planner, info=info)
        self.has_prediction = True
        self.map_checks = {"decisions": 0, "player_equal_to_planner": 0, "map_equal_to_distribution": 0}

    def info_lines(self):
        i = self.info
        lines = [f"world model: {i['label']}", f"experts: {os.path.basename(i['experts'])}",
                 f"reward head: {i['reward_head']}",
                 f"planner: K = {i['guard_samples']} sampled guard futures per action",
                 f"overlay: most likely (MAP) cell of each object, not a sample",
                 f"alpha {i['alpha']:g}   beta {i['beta']:g}   alpha_c {i['alpha_c']:g}"]
        if i.get("overridden"):
            lines.append("NOTE: parameters overridden on the command line; not the final-test setting")
        return lines

    def decide(self, env):
        action, scores, steps = self.planner.decide(env)    # exactly what the evaluation does
        shown = list(steps)
        shown[action] = self._map_step(env, action, steps[action])
        return action, scores, shown

    def _map_step(self, env, action, sampled):
        """The chosen action's predicted next state at the MAP cells (poe.multistep_error rule)."""
        sim = self.planner.simulator
        lm = level_map(env.level_index)
        obs = _observation_from_env(env)
        cells = predict_cells(obs, action, lm, sim.models, sim.support, sim.nu)
        player = cells["player"][0]
        guards = list(cells["patrol"]) + list(cells["chaser"])      # patrols first, then chasers
        kinds = guard_types_for_prediction(env.level_index)
        if len(guards) != len(kinds):
            raise RuntimeError("PoE guard count does not match guard_types_for_prediction")
        self._record_checks(env, action, sampled, player, cells, lm, obs)
        outcome = (CAUGHT if player in guards else
                   EXIT if player == tuple(env.level["exit"]) else CONTINUE)
        return Step(sampled.reward, outcome, player, guards,
                    extra={"overlay": "MAP cells", "sampled_guards_of_the_planner": list(sampled.guards)},
                    coins=sampled.coins)

    def _record_checks(self, env, action, sampled, player, cells, lm, obs):
        """Cross-checks, counted for the headless check: the planner's player cell equals the MAP
        player cell, and the MAP cells agree with the argmax of the simulator's distributions."""
        from poe.objects import make_scene
        sim = self.planner.simulator
        scene = make_scene(obs, lm)
        ok = True
        for kind in ("player", "patrol", "chaser"):
            experts, weights = sim.models[kind]
            for me, cell in zip(scene.instances(kind), cells[kind]):
                distribution = _predict_distribution(scene, me, experts, weights, action,
                                                     sim.support, sim.nu)
                ok &= _map_cell(distribution, lm) == cell
        c = self.map_checks
        c["decisions"] += 1
        c["player_equal_to_planner"] += sampled.player == player
        c["map_equal_to_distribution"] += bool(ok)


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_poe_agent(name, level, overrides=None):
    spec = SPECS[name]
    chosen = dict(_read(spec["params_file"])["chosen"])
    if name == "poe_wm" and chosen != FROZEN_COMBINED:
        raise SystemExit(f"{spec['params_file']} no longer gives the registered {FROZEN_COMBINED}: "
                         f"{chosen}")
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None and k != "samples"}
    chosen.update(overrides)
    kwargs = game_env_kwargs()
    simulator = PoEWorldSimulator(
        expert_file=spec["experts"], fit_report=spec["fit_report"], reward_variant=REWARD_HEAD,
        guard_samples=GUARD_SAMPLES, coin_reward=kwargs["coin_reward"], seed=SAMPLING_SEED,
        rule_based_reward=(len(LEVELS[level]["layout"]) != 10
                           or len(LEVELS[level]["layout"][0]) != 10))
    planner = DepthOnePlanner(simulator, chosen["alpha"], chosen["beta"], seed=0,
                              alpha_c=chosen["alpha_c"])
    info = {"label": spec["label"], "experts": spec["experts"], "fit_report": spec["fit_report"],
            "reward_head": simulator.reward_variant, "guard_samples": GUARD_SAMPLES,
            "overridden": bool(overrides),
            **{k: chosen[k] for k in ("alpha", "beta", "alpha_c")}}
    return PoEViewedAgent(name, level, planner, info)


def _widen_level_choices():
    """wa.parse_args only accepts --level 0, 1, 2. Parse with a placeholder and put the real level
    back afterwards (learning/watch_agent.py is not edited)."""
    original = wa.parse_args

    def parse_args(argv=None):
        argv = list(sys.argv[1:] if argv is None else argv)
        wanted = None
        for i, token in enumerate(argv):
            m = re.fullmatch(r"--level=(\d+)", token)
            if m:
                wanted, argv[i] = int(m.group(1)), "--level=0"
            elif token == "--level" and i + 1 < len(argv) and argv[i + 1].isdigit():
                wanted, argv[i + 1] = int(argv[i + 1]), "0"
        if wanted is not None and wanted not in VIEWER_LEVELS:
            raise SystemExit(f"--level must be one of {VIEWER_LEVELS} "
                             "(6 = Fresh10A, 7 = Fresh10B, 8 = Fresh20x2x2, "
                             "9 = Challenge20x3x3)")
        args = original(argv)
        if wanted is not None:
            args.level = wanted
        return args

    wa.parse_args = parse_args


def build_mlp_agent(level, overrides=None):
    """The planner-augmented MLP planner, built as poe/evaluate_fresh10.build_agents builds it."""
    chosen = dict(_read(MLP_PARAMS_FILE)["chosen"]["world_model"])
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None and k != "samples"}
    chosen.update(overrides)
    simulator = WorldModelSimulator(MLP_WORLD, REWARD_HEAD, detector=MLP_DETECTOR,
                                    coin_reward=game_env_kwargs()["coin_reward"])
    planner = DepthOnePlanner(simulator, chosen["alpha"], chosen["beta"], seed=0,
                              alpha_c=chosen["alpha_c"])
    info = {"alpha": chosen["alpha"], "beta": chosen["beta"], "alpha_c": chosen["alpha_c"],
            "world_model": MLP_WORLD, "reward_head": REWARD_HEAD, "detector": MLP_DETECTOR}
    return ViewedAgent(MLP_AGENT, None, level, planner=planner, info=info)   # overlay on (WorldModelSimulator)


_ORIGINAL_BUILD = wa.build_agent


def install():
    """Register the PoE and MLP agents in the viewer without editing it."""
    _widen_level_choices()
    wa.AGENT_NAMES = tuple(wa.AGENT_NAMES) + tuple(n for n in NEW_AGENTS if n not in wa.AGENT_NAMES)

    def build_agent(name, level, params=None, overrides=None, q_version="v2"):
        if name in POE_AGENTS:
            return build_poe_agent(name, level, overrides)
        if name == MLP_AGENT:
            return build_mlp_agent(level, overrides)
        return _ORIGINAL_BUILD(name, level, params, overrides, q_version)

    wa.build_agent = build_agent


# ------------------------------------------------------------------------ headless checks ----
RESULT_KEY = {"poe_wm": "poe_batch03_plus_batch04", "poe_wm_batch02": "poe_batch02",
              MLP_AGENT: MLP_AGENT, "q_learning": "q_learning", "true_dynamics": "true_dynamics",
              "astar": "astar"}
FINAL10_CASES = [(2, 14021), (0, 14074), (2, 14016), (1, 14058), (1, 14001), (1, 14063), (2, 14000)]
FRESH10_CASES = [(7, 81023), (6, 81045)]
FINAL10_AGENTS = ("poe_wm", "poe_wm_batch02", MLP_AGENT, "q_learning", "true_dynamics", "astar")
FRESH10_AGENTS = ("poe_wm", "poe_wm_batch02", MLP_AGENT, "true_dynamics", "astar")


def make_agent(name, level):
    """The agent exactly as the viewer builds it (the installed build_agent, default parameters)."""
    if name in POE_AGENTS:
        return build_poe_agent(name, level)
    if name == MLP_AGENT:
        return build_mlp_agent(level)
    return _ORIGINAL_BUILD(name, level, wa.load_game_params())


def replay(name, level, seed):
    agent = make_agent(name, level)
    viewer = wa.AgentViewer(agent, level, seed, 5.0, 1.0, "right")
    while not viewer.finished():
        viewer.do_step()
    return agent, viewer


def overlay_text(agent, viewer):
    if not agent.has_prediction:
        return "-"
    n = viewer.pred_counts
    text = f"{n['player_ok']}/{n['steps']} {n['patrol_ok']}/{n['steps']}"
    return text + (f" {n['chaser_ok']}/{n['steps']}" if "chaser" in viewer.guard_kinds else " -")


def check_table(plan):
    """plan: [(results_file, agents, cases)]. Prints one table; returns the rows."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    rows = []
    for results_file, agents, cases in plan:
        recorded = _read(results_file)["planner_results"]
        print(f"\n{results_file}")
        print(f"{'agent':<16}{'level':>5}{'seed':>7}  {'recorded':<14}{'viewer':<14}{'same':>5}   "
              "overlay hits (player patrol chaser, of steps)")
        for name in agents:
            episodes = {(e["level"], e["seed"]): e for e in recorded[RESULT_KEY[name]]["episodes"]}
            for level, seed in cases:
                want = episodes[(level, seed)]
                agent, viewer = replay(name, level, seed)
                ref = f"{want['outcome']}/{want['steps']}"
                got = f"{viewer.env.outcome}/{viewer.env.steps}"
                rows.append((results_file, name, level, seed, ref, got, ref == got))
                print(f"{name:<16}{level:>5}{seed:>7}  {ref:<14}{got:<14}{'yes' if ref == got else 'NO':>5}   "
                      f"{overlay_text(agent, viewer)}", flush=True)
    pygame.quit()
    print()
    for name in dict.fromkeys(r[1] for r in rows):
        mine = [r for r in rows if r[1] == name]
        print(f"{name:<16}{sum(r[6] for r in mine)} of {len(mine)} cases equal the recording")
    print("nothing was changed to force a match")
    return rows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--check-table", action="store_true",
                     help="headless: all agents on the registered cases of the final 10x10 test and "
                          "of Fresh10, one table")
    pre.add_argument("--check-final10", nargs="+", metavar="LEVEL:SEED", default=None)
    pre.add_argument("--check-fresh10", nargs="+", metavar="LEVEL:SEED", default=None)
    pre.add_argument("--check-agent", choices=FINAL10_AGENTS, default="poe_wm")
    known, rest = pre.parse_known_args(argv)
    install()
    if known.check_table:
        rows = check_table([(FINAL10_FILE, FINAL10_AGENTS, FINAL10_CASES),
                            (FRESH10_FILE, FRESH10_AGENTS, FRESH10_CASES)])
        raise SystemExit(0 if all(r[6] for r in rows) else 1)
    for items, file in ((known.check_final10, FINAL10_FILE), (known.check_fresh10, FRESH10_FILE)):
        if items:
            cases = [tuple(int(x) for x in item.split(":")) for item in items]
            rows = check_table([(file, (known.check_agent,), cases)])
            raise SystemExit(0 if all(r[6] for r in rows) else 1)
    wa.main(rest)


if __name__ == "__main__":
    main()
