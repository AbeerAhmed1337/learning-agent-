def player_step_or_bump(scene, me, action):
    if action == 4:
        return me.pos
    if action not in (0, 1, 2, 3):
        return None

    destination = scene.step_cell(me.pos, action)
    if destination == me.pos or scene.is_wall(destination):
        return me.pos
    return destination


def patrol_stay_phase_candidate(scene, me, action):
    if scene.tick % 5 != 4:
        return me.pos
    return None


def patrol_waypoint_phase_candidates(scene, me, action):
    if scene.tick % 5 != 4 or me.target is None:
        return None

    current_distance = scene.distance(me.pos, me.target)
    candidates = [
        cell for cell in scene.neighbors(me.pos)
        if scene.distance(cell, me.target) < current_distance
    ]
    return candidates or None


def chaser_stay_phase_candidate(scene, me, action):
    if scene.tick % 3 != 2:
        return me.pos
    return None


def chaser_memory_phase_candidates(scene, me, action):
    if scene.tick % 3 != 2 or me.last_seen is None or me.memory_left <= 0:
        return None

    current_distance = scene.distance(me.pos, me.last_seen)
    candidates = [
        cell for cell in scene.neighbors(me.pos)
        if scene.distance(cell, me.last_seen) < current_distance
    ]
    return candidates or None


def chaser_detected_target_phase_candidates(scene, me, action):
    if scene.tick % 3 != 2 or me.memory_left > 0:
        return None

    target = scene.step_cell(scene.player.pos, action)
    current_guard_cells = [patrol.pos for patrol in scene.patrols]
    current_guard_cells.extend(chaser.pos for chaser in scene.chasers)
    # Training transitions place newly detected post-action player cells at distance five.
    if target in current_guard_cells or scene.manhattan(me.pos, target) > 5:
        return None

    current_distance = scene.distance(me.pos, target)
    if current_distance is None:
        return None
    candidates = [
        cell for cell in scene.neighbors(me.pos)
        if scene.distance(cell, target) < current_distance
    ]
    return candidates or None


def chaser_untracked_stay_phase_candidate(scene, me, action):
    if scene.tick % 3 != 2 or me.memory_left > 0:
        return None

    target = scene.step_cell(scene.player.pos, action)
    current_guard_cells = [patrol.pos for patrol in scene.patrols]
    current_guard_cells.extend(chaser.pos for chaser in scene.chasers)
    if target in current_guard_cells or scene.manhattan(me.pos, target) > 5:
        return me.pos
    return None

def chaser_freeze_when_player_steps_onto_enemy(scene, me, action):
    # H6: the player steps into a cell that held a chaser or patrol before the move,
    # so every chaser stays put that tick (Ex 31-45, including far chasers in Ex 33, 41).
    p = tuple(scene.player.pos)
    if action == 4:
        new = p
    else:
        c = scene.step_cell(p, action)
        new = p if c is None or scene.is_wall(tuple(c)) else tuple(c)
    if new == p:
        return None
    occupied = set(tuple(o.pos) for o in scene.chasers)
    occupied |= set(tuple(o.pos) for o in scene.patrols)
    if new in occupied:
        return tuple(me.pos)
    return None


def chaser_step_toward_visible_player(scene, me, action):
    # H7-H9, H11: when the player is in sight, the chaser takes one shortest-path step
    # (around walls) toward the player's new cell, breaking ties UP, DOWN, LEFT, RIGHT.
    # It fires only where both sight hypotheses agree the player is seen
    # (distance <= 5 before the chaser moves and <= 4 after).
    p = tuple(scene.player.pos)
    if action == 4:
        new = p
    else:
        c = scene.step_cell(p, action)
        new = p if c is None or scene.is_wall(tuple(c)) else tuple(c)
    occupied = set(tuple(o.pos) for o in scene.chasers)
    occupied |= set(tuple(o.pos) for o in scene.patrols)
    if new in occupied:
        return None
    src = tuple(me.pos)
    if src == new:
        return None
    d = scene.distance(src, new)
    if d is None:
        return None
    step = None
    for a in (0, 1, 2, 3):
        n = scene.step_cell(src, a)
        if n is None:
            continue
        n = tuple(n)
        if n == src or scene.is_wall(n):
            continue
        dn = scene.distance(n, new)
        if dn is not None and dn == d - 1:
            step = n
            break
    if step is None:
        return None
    if scene.manhattan(src, new) <= 5 and scene.manhattan(step, new) <= 4:
        return step
    return None


def chaser_step_when_player_out_of_sight(scene, me, action):
    # H10/H11: the player is out of sight (distance >= 6 before the move; both sight
    # hypotheses agree). Ex 15 is the only example, and in it a step toward last_seen
    # and a step toward the player are the same move, so both candidates are returned.
    # Abstains when memory_left has run out, which no example shows.
    if me.memory_left <= 0:
        return None
    p = tuple(scene.player.pos)
    if action == 4:
        new = p
    else:
        c = scene.step_cell(p, action)
        new = p if c is None or scene.is_wall(tuple(c)) else tuple(c)
    occupied = set(tuple(o.pos) for o in scene.chasers)
    occupied |= set(tuple(o.pos) for o in scene.patrols)
    if new in occupied:
        return None
    src = tuple(me.pos)
    if scene.manhattan(src, new) < 6:
        return None
    cands = []
    for goal in (tuple(me.last_seen), new):
        if goal == src:
            continue
        d = scene.distance(src, goal)
        if d is None:
            continue
        for a in (0, 1, 2, 3):
            n = scene.step_cell(src, a)
            if n is None:
                continue
            n = tuple(n)
            if n == src or scene.is_wall(n):
                continue
            dn = scene.distance(n, goal)
            if dn is not None and dn == d - 1:
                if n not in cands:
                    cands.append(n)
                break
    if not cands:
        return None
    return cands[0] if len(cands) == 1 else cands