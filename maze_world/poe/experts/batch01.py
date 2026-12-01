def player_step_or_bump(scene, me, action):
    if action not in (0, 1, 2, 3):
        return None

    destination = scene.step_cell(me.pos, action)
    if destination == me.pos or scene.is_wall(destination):
        return me.pos
    return destination


def patrol_waypoint_progress_candidates(scene, me, action):
    if me.target is None:
        return None

    current_distance = scene.distance(me.pos, me.target)
    candidates = [
        cell for cell in scene.neighbors(me.pos)
        if scene.distance(cell, me.target) < current_distance
    ]
    return candidates or None


def chaser_memory_progress_candidates(scene, me, action):
    if me.last_seen is None or me.memory_left <= 0:
        return None

    current_distance = scene.distance(me.pos, me.last_seen)
    candidates = [
        cell for cell in scene.neighbors(me.pos)
        if scene.distance(cell, me.last_seen) < current_distance
    ]
    return candidates or None
