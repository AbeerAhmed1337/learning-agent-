"""poe/trivial_experts.py - hand-typed experts used ONLY to test the framework code.

These are NOT results and NOT the LLM-written experts. They exist so the fitting code can be
checked (does a good expert get a large weight, does an always-abstaining expert have no effect).
"""


def player_moves_as_commanded(scene, me, action):
    """The player moves one cell in the commanded direction unless a wall blocks it."""
    return scene.step_cell(me.pos, action)


def player_never_moves(scene, me, action):
    """A deliberately bad expert: the player stays where it is."""
    return me.pos


def patrol_stays_put(scene, me, action):
    """The patrol does not move (true on most ticks)."""
    return me.pos


def chaser_stays_put(scene, me, action):
    """The chaser does not move (true on most ticks)."""
    return me.pos


def patrol_always_abstains(scene, me, action):
    """Has no opinion at all; must not change the fitted model."""
    return None


def patrol_lists_every_cell(scene, me, action):
    """Lists every walkable cell (far more than the allowed maximum): must be rejected."""
    return list(scene.level.cells)


def patrol_lists_self_and_neighbors(scene, me, action):
    """Lists the patrol's own cell and its walkable neighbours (at most 5 cells)."""
    return [me.pos] + scene.neighbors(me.pos)


def patrol_crashes(scene, me, action):
    """Raises an exception; the framework must count it and carry on."""
    raise RuntimeError("deliberate crash for the framework test")
