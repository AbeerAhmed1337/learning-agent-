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
