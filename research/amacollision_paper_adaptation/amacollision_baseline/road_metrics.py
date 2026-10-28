"""Copied from the MAPPO road-consistency sampler for identical metric definitions."""
import math
import logging
import numpy as np
import carla
logger = logging.getLogger(__name__)

def road_consistency_measurement(self, actor_id):
    """Return a map-based, reference-route-independent road-validity sample.

    LDE is measured against the BehaviorAgent target waypoint.  This
    companion measurement instead asks whether the vehicle footprint is on
    a driving lane and whether its heading agrees with the legal lane
    direction.  Junction interiors use the vehicle centre because CARLA's
    lane polygons may not cover every bounding-box corner while turning.
    """
    result = {
        "road_consistency_valid": 0.0,
        "road_footprint_on_driving": 0.0,
        "road_heading_cosine": 0.0,
        "road_heading_consistent": 0.0,
        "road_consistent": 0.0,
    }
    actor = self._actors.get(actor_id)
    if actor is None or self.world is None:
        return result
    try:
        world_map = self.world.get_map()
        transform = actor.get_transform()
        location = actor.get_location()
        lane_type = carla.LaneType.Driving
        exact_waypoint = world_map.get_waypoint(
            location,
            project_to_road=False,
            lane_type=lane_type,
        )
        reference_waypoint = exact_waypoint or world_map.get_waypoint(
            location,
            project_to_road=True,
            lane_type=lane_type,
        )
        if reference_waypoint is None:
            return result

        actor_forward = transform.get_forward_vector()
        lane_forward = reference_waypoint.transform.get_forward_vector()
        actor_norm = math.sqrt(
            actor_forward.x * actor_forward.x
            + actor_forward.y * actor_forward.y
            + actor_forward.z * actor_forward.z
        )
        lane_norm = math.sqrt(
            lane_forward.x * lane_forward.x
            + lane_forward.y * lane_forward.y
            + lane_forward.z * lane_forward.z
        )
        heading_cosine = 0.0
        if actor_norm > 1e-9 and lane_norm > 1e-9:
            heading_cosine = float(
                (
                    actor_forward.x * lane_forward.x
                    + actor_forward.y * lane_forward.y
                    + actor_forward.z * lane_forward.z
                )
                / (actor_norm * lane_norm)
            )
        heading_cosine = float(np.clip(heading_cosine, -1.0, 1.0))
        heading_consistent = bool(heading_cosine > 0.0)

        if exact_waypoint is None:
            footprint_on_driving = False
        elif bool(getattr(exact_waypoint, "is_junction", False)):
            # A centre-on-junction sample is valid even when CARLA omits a
            # lane polygon under one of the turning vehicle's outer corners.
            footprint_on_driving = True
        else:
            bounding_box = getattr(actor, "bounding_box", None)
            get_vertices = getattr(bounding_box, "get_world_vertices", None)
            vertices = list(get_vertices(transform)) if callable(get_vertices) else []
            footprint_on_driving = True
            seen_xy = set()
            for vertex in vertices:
                xy_key = (round(float(vertex.x), 4), round(float(vertex.y), 4))
                if xy_key in seen_xy:
                    continue
                seen_xy.add(xy_key)
                sample_location = carla.Location(
                    x=float(vertex.x),
                    y=float(vertex.y),
                    z=float(location.z),
                )
                if world_map.get_waypoint(
                    sample_location,
                    project_to_road=False,
                    lane_type=lane_type,
                ) is None:
                    footprint_on_driving = False
                    break
            if not vertices:
                footprint_on_driving = True

        result.update(
            {
                "road_consistency_valid": 1.0,
                "road_footprint_on_driving": float(footprint_on_driving),
                "road_heading_cosine": heading_cosine,
                "road_heading_consistent": float(heading_consistent),
                "road_consistent": float(footprint_on_driving and heading_consistent),
            }
        )
    except Exception:
        logger.debug(
            "Could not compute road-consistency measurement for actor %s",
            actor_id,
            exc_info=True,
        )
    return result
