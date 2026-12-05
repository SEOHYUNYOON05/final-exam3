import json
import math
import os
import random
import struct
from datetime import date, datetime, timedelta
from pathlib import Path
from tkinter import colorchooser, messagebox, simpledialog

import numpy as np
from panda3d.core import TransparencyAttrib
from ursina import (
    AmbientLight,
    Button,
    DirectionalLight,
    Entity,
    Mesh,
    Slider,
    SphereCollider,
    Text,
    Ursina,
    Vec3,
    application,
    camera,
    color,
    destroy,
    mouse,
    scene,
    time,
    window,
)
from ursina.models.procedural.cone import Cone
from ursina.models.procedural.cylinder import Cylinder
from ursina.shaders import lit_with_shadows_shader, unlit_shader
from winotify import Notification, audio


FONT_PATH = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "NanumGothic.ttf"
if not FONT_PATH.is_file():
    raise FileNotFoundError(
        "NanumGothic.ttf is required at {}".format(FONT_PATH),
    )
application.fonts_folder = FONT_PATH.parent
Text.default_font = FONT_PATH.name

APP_DATA_DIR = Path(
    os.environ.get("LOCALAPPDATA", str(Path.home())),
) / "CatDesigner"
SCHEDULE_PATH = APP_DATA_DIR / "care_schedule.json"
WEEKDAY_NAMES = ("월", "화", "수", "목", "금", "토", "일")
WEEKDAY_INDEX = {name: index for index, name in enumerate(WEEKDAY_NAMES)}
CARE_TASKS = {
    "feeding": {
        "page": "daily", "kind": "daily", "name": "밥 주기",
        "frequency": "하루 2~3회", "min_count": 2, "max_count": 3,
    },
    "water": {
        "page": "daily", "kind": "daily", "name": "물그릇 갈기",
        "frequency": "하루 1~2회", "min_count": 1, "max_count": 2,
    },
    "litter_clean": {
        "page": "daily", "kind": "daily", "name": "화장실 청소",
        "frequency": "하루 최소 2회", "min_count": 2, "max_count": None,
    },
    "play": {
        "page": "daily", "kind": "daily", "name": "사냥놀이",
        "frequency": "하루 1~2회", "min_count": 1, "max_count": 2,
    },
    "brushing": {
        "page": "weekly", "kind": "weekly", "name": "빗질",
        "frequency": "주 2~3회 이상", "min_count": 2, "max_count": 3,
    },
    "tooth_brushing": {
        "page": "weekly", "kind": "weekly", "name": "양치질",
        "frequency": "주 2~3회", "min_count": 2, "max_count": 3,
    },
    "nails_ears": {
        "page": "monthly", "kind": "interval", "name": "발톱 깎기·귀 청소",
        "frequency": "2~3주에 1회", "min_weeks": 2, "max_weeks": 3,
    },
    "litter_full": {
        "page": "monthly", "kind": "interval", "name": "화장실 전체 갈이",
        "frequency": "2~4주에 1회", "min_weeks": 2, "max_weeks": 4,
    },
    "health_check": {
        "page": "monthly", "kind": "yearly", "name": "건강검진",
        "frequency": "연 1회",
    },
}


def load_reference_cat_meshes(path):
    data = path.read_bytes()
    magic, version, declared_length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or declared_length != len(data):
        raise ValueError("Invalid GLB model: {}".format(path))

    json_chunk = None
    binary_chunk = None
    offset = 12
    while offset < len(data):
        chunk_length, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        chunk = data[offset:offset + chunk_length]
        offset += chunk_length
        if chunk_type == b"JSON":
            json_chunk = json.loads(chunk.decode("utf-8").rstrip("\x00 "))
        elif chunk_type == b"BIN\x00":
            binary_chunk = chunk

    if json_chunk is None or binary_chunk is None:
        raise ValueError("GLB is missing its JSON or binary chunk: {}".format(path))

    component_types = {
        5121: np.dtype(np.uint8),
        5123: np.dtype(np.uint16),
        5125: np.dtype(np.uint32),
        5126: np.dtype(np.float32),
    }
    component_counts = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
    }

    def read_accessor(accessor_index):
        accessor = json_chunk["accessors"][accessor_index]
        view = json_chunk["bufferViews"][accessor["bufferView"]]
        dtype = component_types[accessor["componentType"]]
        component_count = component_counts[accessor["type"]]
        item_size = dtype.itemsize
        stride = view.get("byteStride", component_count * item_size)
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.ndarray(
            shape=(accessor["count"], component_count),
            dtype=dtype,
            buffer=binary_chunk,
            offset=start,
            strides=(stride, item_size),
        ).copy()

    def node_matrix(node):
        if "matrix" in node:
            return np.asarray(node["matrix"], dtype=np.float64).reshape(
                (4, 4),
            ).T

        matrix = np.eye(4)
        matrix[:3, 3] = node.get("translation", (0, 0, 0))
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        matrix[:3, :3] = np.asarray(
            (
                (1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
                 2 * (x * z + y * w)),
                (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                 2 * (y * z - x * w)),
                (2 * (x * z - y * w), 2 * (y * z + x * w),
                 1 - 2 * (x * x + y * y)),
            ),
            dtype=np.float64,
        )
        matrix[:3, :3] *= np.asarray(
            node.get("scale", (1, 1, 1)), dtype=np.float64,
        )
        return matrix

    nodes = json_chunk["nodes"]
    mesh_node_index = next(
        index for index, node in enumerate(nodes)
        if node.get("mesh") == 0
    )
    global_matrices = {}

    def visit_node(index, parent_matrix):
        current_matrix = parent_matrix @ node_matrix(nodes[index])
        global_matrices[index] = current_matrix
        for child in nodes[index].get("children", ()):
            visit_node(child, current_matrix)

    for root_node in json_chunk["scenes"][0]["nodes"]:
        visit_node(root_node, np.eye(4))

    transform = global_matrices[mesh_node_index]
    normal_transform = np.linalg.inv(transform[:3, :3]).T
    materials = json_chunk.get("materials", ())
    mesh_parts = {}
    for primitive in json_chunk["meshes"][0]["primitives"]:
        if primitive.get("mode", 4) != 4:
            raise ValueError("Only triangle meshes are supported in {}".format(path))
        attributes = primitive["attributes"]
        positions = read_accessor(attributes["POSITION"]).astype(np.float64)
        normals = read_accessor(attributes["NORMAL"]).astype(np.float64)
        homogeneous_positions = np.column_stack(
            (positions, np.ones(len(positions))),
        )
        positions = (homogeneous_positions @ transform.T)[:, :3]
        normals = normals @ normal_transform
        normal_lengths = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(normal_lengths[:, None], 1e-8)
        indices = read_accessor(primitive["indices"]).reshape(-1)
        if len(indices) % 3:
            raise ValueError("GLB triangle index count is invalid: {}".format(path))

        center = positions.mean(axis=0)
        material_name = materials[primitive["material"]]["name"]
        mesh = Mesh(
            vertices=(positions - center).tolist(),
            triangles=indices.reshape(-1, 3).tolist(),
            normals=normals.tolist(),
        )
        mesh.setTwoSided(True)
        mesh_parts[material_name] = (mesh, tuple(float(v) for v in center))

    return mesh_parts


def create_flat_ellipse_mesh(segments=32, reverse=False):
    vertices = [(0, 0, 0)]
    vertices.extend(
        (
            0.5 * math.cos(2 * math.pi * index / segments),
            0.5 * math.sin(2 * math.pi * index / segments),
            0,
        )
        for index in range(segments)
    )
    triangles = [
        (
            0,
            (index + 1) % segments + 1 if reverse else index + 1,
            index + 1 if reverse else (index + 1) % segments + 1,
        )
        for index in range(segments)
    ]
    return Mesh(
        vertices=vertices,
        triangles=triangles,
        normals=[(0, 0, -1 if reverse else 1)] * len(vertices),
    )


def create_curved_tail_mesh(control_points, radius=0.09, segments=12):
    points = np.asarray(control_points, dtype=np.float64)
    centers = []
    for index in range(len(points) - 1):
        p0 = points[max(index - 1, 0)]
        p1 = points[index]
        p2 = points[index + 1]
        p3 = points[min(index + 2, len(points) - 1)]
        for step in range(8):
            t = step / 8
            centers.append(
                0.5 * (
                    2 * p1
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3
                )
            )
    centers.append(points[-1])
    centers = np.asarray(centers)

    vertices = []
    normals = []
    for index, center in enumerate(centers):
        previous = centers[max(index - 1, 0)]
        following = centers[min(index + 1, len(centers) - 1)]
        tangent = following - previous
        tangent /= max(np.linalg.norm(tangent), 1e-8)
        reference = np.asarray((0, 0, 1), dtype=np.float64)
        normal = np.cross(tangent, reference)
        if np.linalg.norm(normal) < 1e-8:
            reference = np.asarray((0, 1, 0), dtype=np.float64)
            normal = np.cross(tangent, reference)
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent, normal)
        progress = index / max(len(centers) - 1, 1)
        local_radius = radius * (0.85 + 0.22 * math.sin(math.pi * progress))
        for side in range(segments):
            angle = 2 * math.pi * side / segments
            radial = math.cos(angle) * normal + math.sin(angle) * binormal
            vertices.append(center + local_radius * radial)
            normals.append(radial)

    triangles = []
    for row in range(len(centers) - 1):
        for side in range(segments):
            current = row * segments + side
            next_side = row * segments + (side + 1) % segments
            next_row = (row + 1) * segments + side
            next_corner = (row + 1) * segments + (side + 1) % segments
            triangles.extend(
                ((current, next_side, next_row),
                 (next_side, next_corner, next_row)),
            )

    mesh = Mesh(
        vertices=np.asarray(vertices).tolist(),
        triangles=triangles,
        normals=np.asarray(normals).tolist(),
    )
    mesh.setTwoSided(True)
    return mesh


def create_food_bowl_mesh(segments=48):
    profile = (
        (0.24, 0.02),
        (0.31, 0.035),
        (0.39, 0.12),
        (0.45, 0.2),
        (0.41, 0.21),
        (0.37, 0.16),
        (0.29, 0.1),
        (0.16, 0.07),
    )
    vertices = []
    normals = []
    for ring_index, (radius, height) in enumerate(profile):
        inner_surface = ring_index >= 4
        rim_surface = ring_index in (3, 4)
        for segment in range(segments):
            angle = 2 * math.pi * segment / segments
            cosine, sine = math.cos(angle), math.sin(angle)
            vertices.append((radius * cosine, height, radius * sine))
            if rim_surface:
                normal = (0, 1, 0)
            elif inner_surface:
                normal = (-cosine * 0.8, 0.6, -sine * 0.8)
            else:
                normal = (cosine * 0.8, -0.6, sine * 0.8)
            normals.append(normal)

    bottom_center = len(vertices)
    vertices.append((0, profile[0][1], 0))
    normals.append((0, -1, 0))
    inside_center = len(vertices)
    vertices.append((0, 0.065, 0))
    normals.append((0, 1, 0))
    triangles = []
    for ring in range(len(profile) - 1):
        inner_start = ring * segments
        outer_start = (ring + 1) * segments
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            triangles.extend(
                (
                    (inner_start + segment,
                     outer_start + segment,
                     outer_start + next_segment),
                    (inner_start + segment,
                     outer_start + next_segment,
                     inner_start + next_segment),
                )
            )
    last_ring = (len(profile) - 1) * segments
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        triangles.extend(
            (
                (bottom_center, segment, next_segment),
                (inside_center, last_ring + next_segment,
                 last_ring + segment),
            )
        )

    mesh = Mesh(
        vertices=vertices,
        triangles=triangles,
        normals=normals,
    )
    mesh.setTwoSided(True)
    return mesh


def create_helical_rope_mesh(turns=20, height=1.15, radius=0.18):
    ring_segments = 8
    path_segments = turns * 12
    tube_radius = 0.018
    vertices = []
    normals = []
    for path_index in range(path_segments + 1):
        progress = path_index / path_segments
        angle = 2 * math.pi * turns * progress
        cosine, sine = math.cos(angle), math.sin(angle)
        tangent = np.asarray(
            (
                -radius * sine * 2 * math.pi * turns,
                height,
                radius * cosine * 2 * math.pi * turns,
            ),
            dtype=float,
        )
        tangent /= np.linalg.norm(tangent)
        radial = np.asarray((cosine, 0, sine), dtype=float)
        vertical = np.cross(tangent, radial)
        vertical /= np.linalg.norm(vertical)
        center = np.asarray(
            (radius * cosine, height * progress, radius * sine),
            dtype=float,
        )
        for ring_index in range(ring_segments):
            ring_angle = 2 * math.pi * ring_index / ring_segments
            normal = radial * math.cos(ring_angle) + vertical * math.sin(ring_angle)
            point = center + normal * tube_radius
            vertices.append(tuple(float(value) for value in point))
            normals.append(tuple(float(value) for value in normal))

    triangles = []
    for path_index in range(path_segments):
        current_ring = path_index * ring_segments
        next_ring = (path_index + 1) * ring_segments
        for ring_index in range(ring_segments):
            next_index = (ring_index + 1) % ring_segments
            current = current_ring + ring_index
            next_path = next_ring + ring_index
            next_ring_vertex = current_ring + next_index
            next_corner = next_ring + next_index
            triangles.extend(
                (
                    (current, next_corner, next_path),
                    (current, next_ring_vertex, next_corner),
                )
            )

    mesh = Mesh(
        vertices=vertices,
        triangles=triangles,
        normals=normals,
    )
    mesh.setTwoSided(True)
    return mesh


def create_rounded_platform_mesh(width, depth, height, corner_radius=0.16):
    corner_segments = 8
    half_width = width / 2
    half_depth = depth / 2
    corners = (
        (half_width - corner_radius, half_depth - corner_radius, 0),
        (-half_width + corner_radius, half_depth - corner_radius, 90),
        (-half_width + corner_radius, -half_depth + corner_radius, 180),
        (half_width - corner_radius, -half_depth + corner_radius, 270),
    )
    contour = []
    for center_x, center_z, start_angle in corners:
        for segment in range(corner_segments + 1):
            angle = math.radians(
                start_angle + 90 * segment / corner_segments,
            )
            cosine, sine = math.cos(angle), math.sin(angle)
            contour.append(
                (
                    center_x + corner_radius * cosine,
                    center_z + corner_radius * sine,
                    cosine,
                    sine,
                )
            )

    vertices = []
    normals = []
    triangles = []
    count = len(contour)
    for y in (0, height):
        for x, z, normal_x, normal_z in contour:
            vertices.append((x, y, z))
            normals.append((normal_x, 0, normal_z))
    for index in range(count):
        next_index = (index + 1) % count
        triangles.extend(
            (
                (index, next_index, count + index),
                (next_index, count + next_index, count + index),
            )
        )

    top_center = len(vertices)
    vertices.append((0, height, 0))
    normals.append((0, 1, 0))
    top_ring = len(vertices)
    for x, z, _, _ in contour:
        vertices.append((x, height, z))
        normals.append((0, 1, 0))
    bottom_center = len(vertices)
    vertices.append((0, 0, 0))
    normals.append((0, -1, 0))
    bottom_ring = len(vertices)
    for x, z, _, _ in contour:
        vertices.append((x, 0, z))
        normals.append((0, -1, 0))
    for index in range(count):
        next_index = (index + 1) % count
        triangles.extend(
            (
                (top_center, top_ring + next_index, top_ring + index),
                (bottom_center, bottom_ring + index, bottom_ring + next_index),
            )
        )

    mesh = Mesh(vertices=vertices, triangles=triangles, normals=normals)
    mesh.setTwoSided(True)
    return mesh


def create_open_tunnel_mesh(
    length=0.92,
    outer_radius=0.43,
    inner_radius=0.34,
    radial_segments=40,
    axial_segments=8,
):
    vertices = []
    normals = []
    ring_size = (axial_segments + 1) * radial_segments
    for radius, normal_sign in (
        (outer_radius, 1),
        (inner_radius, -1),
    ):
        for axial_index in range(axial_segments + 1):
            z = length * axial_index / axial_segments
            for segment in range(radial_segments):
                angle = 2 * math.pi * segment / radial_segments
                cosine, sine = math.cos(angle), math.sin(angle)
                vertices.append((radius * cosine, radius * sine, z))
                normals.append(
                    (normal_sign * cosine, normal_sign * sine, 0),
                )

    triangles = []
    for surface in range(2):
        start = surface * ring_size
        for axial_index in range(axial_segments):
            current_ring = start + axial_index * radial_segments
            next_ring = current_ring + radial_segments
            for segment in range(radial_segments):
                next_segment = (segment + 1) % radial_segments
                current = current_ring + segment
                next_angle = current_ring + next_segment
                next_axial = next_ring + segment
                next_corner = next_ring + next_segment
                if surface == 0:
                    triangles.extend(
                        (
                            (current, next_corner, next_axial),
                            (current, next_angle, next_corner),
                        )
                    )
                else:
                    triangles.extend(
                        (
                            (current, next_axial, next_corner),
                            (current, next_corner, next_angle),
                        )
                    )

    mesh = Mesh(vertices=vertices, triangles=triangles, normals=normals)
    mesh.setTwoSided(True)
    return mesh


def create_torus_mesh(
    ring_radius,
    tube_radius=0.025,
    ring_segments=40,
    tube_segments=8,
):
    vertices = []
    normals = []
    for ring_index in range(ring_segments):
        ring_angle = 2 * math.pi * ring_index / ring_segments
        cosine, sine = math.cos(ring_angle), math.sin(ring_angle)
        for tube_index in range(tube_segments):
            tube_angle = 2 * math.pi * tube_index / tube_segments
            tube_cosine = math.cos(tube_angle)
            tube_sine = math.sin(tube_angle)
            normal = (
                tube_cosine * cosine,
                tube_sine,
                tube_cosine * sine,
            )
            vertices.append(
                (
                    (ring_radius + tube_radius * tube_cosine) * cosine,
                    tube_radius * tube_sine,
                    (ring_radius + tube_radius * tube_cosine) * sine,
                )
            )
            normals.append(normal)

    triangles = []
    for ring_index in range(ring_segments):
        next_ring = (ring_index + 1) % ring_segments
        for tube_index in range(tube_segments):
            next_tube = (tube_index + 1) % tube_segments
            current = ring_index * tube_segments + tube_index
            along_ring = next_ring * tube_segments + tube_index
            along_tube = ring_index * tube_segments + next_tube
            corner = next_ring * tube_segments + next_tube
            triangles.extend(
                (
                    (current, along_ring, corner),
                    (current, corner, along_tube),
                )
            )

    mesh = Mesh(vertices=vertices, triangles=triangles, normals=normals)
    mesh.setTwoSided(True)
    return mesh


def create_hammock_mesh(width=1.05, depth=0.64, sag=0.32):
    width_segments = 18
    depth_segments = 10
    vertices = []
    normals = []
    for width_index in range(width_segments + 1):
        u = width_index / width_segments
        x = (u - 0.5) * width
        y = -sag * math.sin(math.pi * u)
        derivative = -sag * math.pi * math.cos(math.pi * u) / width
        normal = np.asarray((-derivative, 1, 0), dtype=float)
        normal /= np.linalg.norm(normal)
        for depth_index in range(depth_segments + 1):
            v = depth_index / depth_segments
            z = (v - 0.5) * depth
            vertices.append((x, y, z))
            normals.append(tuple(float(value) for value in normal))

    triangles = []
    row_size = depth_segments + 1
    for width_index in range(width_segments):
        for depth_index in range(depth_segments):
            current = width_index * row_size + depth_index
            next_depth = current + 1
            next_width = current + row_size
            next_corner = next_width + 1
            triangles.extend(
                (
                    (current, next_depth, next_width),
                    (next_width, next_depth, next_corner),
                )
            )

    mesh = Mesh(vertices=vertices, triangles=triangles, normals=normals)
    mesh.setTwoSided(True)
    return mesh


def create_square_panel_with_circular_hole_mesh(
    width,
    height,
    hole_radius,
    thickness=0.06,
    segments=48,
):
    vertices = []
    normals = []
    triangles = []
    for z, normal_sign in (
        (-thickness / 2, -1),
        (thickness / 2, 1),
    ):
        ring_start = len(vertices)
        for radius, is_outer in (
            (hole_radius, False),
            (0, True),
        ):
            for segment in range(segments):
                angle = 2 * math.pi * segment / segments
                cosine, sine = math.cos(angle), math.sin(angle)
                if is_outer:
                    scale = min(
                        (width / 2) / max(abs(cosine), 1e-8),
                        (height / 2) / max(abs(sine), 1e-8),
                    )
                    x, y = scale * cosine, scale * sine
                else:
                    x, y = radius * cosine, radius * sine
                vertices.append((x, y, z))
                normals.append((0, 0, normal_sign))
        inner_start = ring_start
        outer_start = ring_start + segments
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            inner = inner_start + segment
            inner_next = inner_start + next_segment
            outer = outer_start + segment
            outer_next = outer_start + next_segment
            if normal_sign > 0:
                triangles.extend(
                    (
                        (inner, outer, outer_next),
                        (inner, outer_next, inner_next),
                    )
                )
            else:
                triangles.extend(
                    (
                        (inner, outer_next, outer),
                        (inner, inner_next, outer_next),
                    )
                )

    front_start = segments * 2
    back_start = 0
    for ring_index in range(2):
        current_start = back_start + ring_index * segments
        next_start = front_start + ring_index * segments
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            current = current_start + segment
            current_next = current_start + next_segment
            next_layer = next_start + segment
            next_layer_next = next_start + next_segment
            if ring_index == 0:
                triangles.extend(
                    (
                        (current, next_layer_next, next_layer),
                        (current, current_next, next_layer_next),
                    )
                )
            else:
                triangles.extend(
                    (
                        (current, next_layer, next_layer_next),
                        (current, next_layer_next, current_next),
                    )
                )

    mesh = Mesh(vertices=vertices, triangles=triangles, normals=normals)
    mesh.setTwoSided(True)
    return mesh


def create_glass_hemisphere_mesh(
    radius=0.56,
    radial_segments=40,
    hemisphere_segments=12,
):
    vertices = []
    normals = []
    for hemisphere_index in range(hemisphere_segments + 1):
        angle = math.pi / 2 * hemisphere_index / hemisphere_segments
        ring_radius = radius * math.cos(angle)
        y = -radius * math.sin(angle)
        for segment in range(radial_segments):
            ring_angle = 2 * math.pi * segment / radial_segments
            cosine, sine = math.cos(ring_angle), math.sin(ring_angle)
            vertices.append(
                (ring_radius * cosine, y, ring_radius * sine),
            )
            normals.append(
                (
                    math.cos(angle) * cosine,
                    -math.sin(angle),
                    math.cos(angle) * sine,
                )
            )

    triangles = []
    for hemisphere_index in range(hemisphere_segments):
        current_ring = hemisphere_index * radial_segments
        next_ring = current_ring + radial_segments
        for segment in range(radial_segments):
            next_segment = (segment + 1) % radial_segments
            current = current_ring + segment
            next_angle = current_ring + next_segment
            next_hemisphere = next_ring + segment
            next_corner = next_ring + next_segment
            triangles.extend(
                (
                    (current, next_angle, next_hemisphere),
                    (next_angle, next_corner, next_hemisphere),
                )
            )

    mesh = Mesh(vertices=vertices, triangles=triangles, normals=normals)
    mesh.setTwoSided(True)
    return mesh


class CatDesigner(Entity):
    def __init__(self):
        super().__init__(name="cat_designer_controller")

        self.colors = {
            "fur": "#A7ADB2",
            "eye": "#B98A55",
            "pupil": "#171311",
            "nose": "#D98991",
            "inner_ear": "#D9979B",
        }
        self.color_parts = {name: [] for name in self.colors}
        self.pattern_parts = []
        self.color_swatches = {}
        self.pupils = []
        self.legs = []
        self.tail_root = None
        self.cat_accessories = []
        self.heart_particles = []
        self.heart_cooldown = 0
        self.head_rotation_target = 0
        self.rotation_drag_active = False
        self.walk_state = "IDLE"
        self.walk_target = None
        self.walk_state_timer = random.uniform(1.2, 3.0)
        self.walk_speed = 0.65
        self.walk_turn_response = 5.0
        self.walk_phase = 0.0
        self.walk_blend = 0.0
        self.walk_clock = 0.0
        self.head_base_pitch = -4
        self.walk_bounds = (1.0, 4.4, -4.2, 2.125)
        self.cat_floor_y = 0.08

        self.cat_base_scale = 1.05
        self.initial_cat_rotation = 22
        self.pupil_shapes = ["원본", "세로", "둥근", "작은 점"]
        self.patterns = ["단색", "줄무늬", "점무늬", "삼색"]
        self.pupil_shape = "원본"
        self.pattern = "줄무늬"
        try:
            self.schedules = self.load_schedules()
        except (OSError, ValueError) as error:
            messagebox.showerror("일정 불러오기 실패", str(error))
            raise
        self.notification_queue = []
        self.reminder_hide_at = None
        self.last_reminder_check = None
        self.current_schedule_page = "daily"

        Entity.default_shader = lit_with_shadows_shader
        self.build_room()
        self.build_cat()
        self.update_pupil_shape()
        self.build_ui()
        self.apply_pattern()
        self.refresh_schedule_summaries()

    def build_room(self):
        window.color = color.hex("#F8E7EC")
        camera.position = (0, 4.0, -13.5)
        camera.look_at((0.2, 2.0, 1.4))
        camera.fov = 52

        AmbientLight(color=color.rgba(0.64, 0.64, 0.64, 1))
        DirectionalLight(
            shadows=True,
            color=color.rgba(0.9, 0.9, 0.9, 1),
            rotation=(35, -35, 0),
        )

        self.add_room_part(
            "cube", (0, 4.2, 4.35), (14.5, 8.4, 0.18), "#F8E7EC",
        )
        self.add_room_part(
            "cube", (0, -0.08, -0.5), (14.5, 0.16, 14), "#68452F",
        )
        self.build_wood_floor()
        self.add_room_part(
            "cube", (0, 0.18, 4.19), (14.5, 0.36, 0.12), "#EBD5DD",
        )

        self.build_window()
        self.build_wall_picture()
        self.build_plant()
        self.build_cat_accessories()

    def add_room_part(self, model, position, scale, color_hex, rotation=(0, 0, 0)):
        return Entity(
            model=model,
            position=position,
            scale=scale,
            rotation=rotation,
            color=color.hex(color_hex),
            shader=lit_with_shadows_shader,
        )

    def build_wood_floor(self):
        floor_left, floor_right = -7.25, 7.25
        floor_front, floor_back = -7.5, 6.5
        plank_length = 3.625
        row_count = 18
        plank_colors = ("#A66E45", "#B67B4D", "#C18A5A", "#9C633E", "#AA7149")
        row_depth = (floor_back - floor_front) / row_count

        for row in range(row_count):
            z = floor_front + (row + 0.5) * row_depth
            offset = 0 if row % 2 == 0 else -plank_length / 2
            x = floor_left + offset
            segment = 0
            while x < floor_right:
                left = max(x, floor_left)
                right = min(x + plank_length, floor_right)
                if right - left > 0.05:
                    self.add_room_part(
                        "cube",
                        ((left + right) / 2, 0.013, z),
                        (right - left - 0.025, 0.026, row_depth - 0.025),
                        plank_colors[(row + segment) % len(plank_colors)],
                    )
                x += plank_length
                segment += 1

    def build_window(self):
        x, y = -4.25, 4.35
        self.add_room_part(
            "cube", (x, y, 4.19), (2.55, 2.75, 0.12), "#B79678",
        )
        self.add_room_part(
            "cube", (x, y, 4.10), (2.28, 2.48, 0.1), "#B9D9E1",
        )
        self.add_room_part(
            "sphere", (x + 0.55, y + 0.72, 4.0),
            (0.36, 0.36, 0.08), "#F7D893",
        )
        self.add_room_part(
            "sphere", (x - 0.38, y - 0.48, 4.0),
            (1.15, 0.72, 0.12), "#9DBE9B",
        )
        self.add_room_part(
            "sphere", (x + 0.52, y - 0.66, 3.98),
            (1.0, 0.54, 0.12), "#789B79",
        )
        self.add_room_part(
            "cube", (x, y, 3.91), (0.09, 2.5, 0.1), "#FFF9EF",
        )
        self.add_room_part(
            "cube", (x, y, 3.9), (2.3, 0.09, 0.1), "#FFF9EF",
        )
        self.add_room_part(
            "cube", (x, y - 1.38, 4.0), (2.8, 0.16, 0.35), "#B99575",
        )

    def build_wall_picture(self):
        x, y = 4.2, 4.65
        self.add_room_part(
            "cube", (x, y, 4.18), (1.9, 1.95, 0.12), "#A87958",
        )
        self.add_room_part(
            "cube", (x, y, 4.08), (1.58, 1.63, 0.09), "#F7F0E3",
        )
        self.add_room_part(
            "sphere", (x + 0.38, y + 0.43, 3.98),
            (0.34, 0.34, 0.08), "#E9BF76",
        )
        self.add_room_part(
            "sphere", (x - 0.25, y - 0.35, 3.97),
            (0.72, 0.45, 0.08), "#A7BB98",
        )
        self.add_room_part(
            "sphere", (x + 0.38, y - 0.48, 3.95),
            (0.78, 0.32, 0.08), "#7F9B7B",
        )

    def build_plant(self):
        x, z = 5.3, 3.15
        self.add_room_part(
            Cylinder(resolution=24), (x, 0.42, z),
            (0.72, 0.76, 0.72), "#C78368",
        )
        self.add_room_part(
            Cylinder(resolution=24), (x, 0.83, z),
            (0.79, 0.12, 0.79), "#98644F",
        )
        self.add_room_part(
            "cube", (x, 1.45, z), (0.08, 1.2, 0.08), "#66865E",
        )
        for position, scale, leaf_color in (
            ((x - 0.34, 1.78, z), (0.62, 0.24, 0.2), "#78966B"),
            ((x + 0.34, 1.95, z), (0.62, 0.24, 0.2), "#88A477"),
            ((x - 0.3, 1.35, z), (0.58, 0.22, 0.2), "#91A980"),
            ((x + 0.2, 2.35, z), (0.56, 0.23, 0.2), "#78966B"),
            ((x + 0.4, 1.48, z), (0.56, 0.22, 0.2), "#91A980"),
        ):
            self.add_room_part("sphere", position, scale, leaf_color)

    def add_cat_accessory_part(
        self,
        model,
        position,
        scale,
        color_hex,
        rotation=(0, 0, 0),
    ):
        part = self.add_room_part(
            model,
            position,
            scale,
            color_hex,
            rotation=rotation,
        )
        self.cat_accessories.append(part)
        return part

    def build_cat_accessories(self):
        self.build_food_bowl(3.0, -5.5)
        self.build_litter_box(5.3, -5.2)
        self.build_cat_tree(-0.2, 3.4)

    def build_food_bowl(self, x, z):
        self.add_cat_accessory_part(
            Cylinder(resolution=32),
            (x, 0.045, z),
            (0.66, 0.09, 0.66),
            "#8D6651",
        )
        self.add_cat_accessory_part(
            create_food_bowl_mesh(),
            (x, 0.025, z),
            (1, 1, 1),
            "#DCCAB4",
        )
        for offset_x, offset_z, size in (
            (-0.2, -0.06, 0.055), (-0.12, -0.17, 0.05),
            (0.01, -0.2, 0.06), (0.18, -0.11, 0.05),
            (0.2, 0.05, 0.055), (0.08, 0.17, 0.05),
            (-0.08, 0.12, 0.06), (-0.2, 0.08, 0.045),
        ):
            self.add_cat_accessory_part(
                "sphere",
                (x + offset_x, 0.15, z + offset_z),
                (size * 1.7, size, size),
                "#BE955F",
            )

    def build_litter_box(self, x, z):
        self.add_cat_accessory_part(
            "cube",
            (x, 0.1, z),
            (1.45, 0.2, 1.0),
            "#9E9184",
        )
        self.add_cat_accessory_part(
            "sphere",
            (x, 0.205, z),
            (1.23, 0.12, 0.78),
            "#D6C19A",
        )
        wall_color = "#B9AA9A"
        walls = (
            ((x, 0.22, z - 0.45), (1.45, 0.16, 0.1)),
            ((x, 0.29, z + 0.45), (1.45, 0.3, 0.1)),
            ((x - 0.675, 0.27, z), (0.1, 0.25, 0.8)),
            ((x + 0.675, 0.27, z), (0.1, 0.25, 0.8)),
        )
        for position, scale in walls:
            self.add_cat_accessory_part(
                "cube",
                position,
                scale,
                wall_color,
            )
        for offset_x in (-0.66, 0.66):
            for offset_z in (-0.43, 0.43):
                self.add_cat_accessory_part(
                    "sphere",
                    (x + offset_x, 0.27, z + offset_z),
                    (0.15, 0.28, 0.15),
                    wall_color,
                )
        sand_colors = ("#C8B188", "#D7C39B", "#BFA77C")
        for row in range(5):
            for column in range(7):
                offset_x = (column - 3) * 0.15
                offset_z = (row - 2) * 0.12 + (row % 2) * 0.025
                if (offset_x / 0.56) ** 2 + (offset_z / 0.34) ** 2 <= 1:
                    self.add_cat_accessory_part(
                        "sphere",
                        (x + offset_x, 0.26, z + offset_z),
                        (0.035, 0.014, 0.028),
                        sand_colors[(row + column) % len(sand_colors)],
                    )

    def add_cat_tower_platform(
        self,
        x,
        z,
        bottom_y,
        width,
        depth,
        color_hex="#D9C6A4",
    ):
        return self.add_cat_accessory_part(
            create_rounded_platform_mesh(width, depth, 0.14, 0.14),
            (x, bottom_y, z),
            (1, 1, 1),
            color_hex,
        )

    def add_cat_tower_pillar(self, x, z, top_y, floor_y=0.2):
        height = top_y - floor_y
        self.add_cat_accessory_part(
            Cylinder(resolution=24),
            (x, floor_y, z),
            (0.4, height, 0.4),
            "#CBB58F",
        )
        self.add_cat_accessory_part(
            create_helical_rope_mesh(
                turns=max(12, round(height * 11)),
                height=height,
                radius=0.19,
            ),
            (x, floor_y, z),
            (1, 1, 1),
            "#D9C6A4",
        )

    def build_cat_tree(self, x, z):
        self.add_cat_accessory_part(
            create_rounded_platform_mesh(3.0, 1.65, 0.18, 0.2),
            (x, 0, z),
            (1, 1, 1),
            "#B8946B",
        )
        self.add_cat_accessory_part(
            create_rounded_platform_mesh(2.92, 1.57, 0.055, 0.17),
            (x, 0.16, z),
            (1, 1, 1),
            "#E2D2B5",
        )

        for offset_x, offset_z, top_y in (
            (-1.05, 0.5, 7.86),
            (1.05, 0.5, 7.86),
            (-1.05, -0.46, 3.58),
            (1.05, -0.46, 4.41),
            (1.05, 0.02, 7.86),
            (-0.42, 0.02, 3.58),
        ):
            self.add_cat_tower_pillar(x + offset_x, z + offset_z, top_y)

        self.add_cat_tower_platform(
            x - 0.44, z + 0.02, 2.0, 1.14, 1.08, "#D5C09A",
        )
        self.add_cat_tower_platform(
            x + 0.32, z + 0.18, 2.18, 1.3, 0.98, "#E4D4B8",
        )
        self.add_cat_tower_platform(
            x - 0.42, z + 0.02, 3.58, 1.25, 1.08, "#DCCAA8",
        )
        self.add_cat_tower_platform(
            x + 0.32, z + 0.18, 4.41, 1.22, 1.02, "#E4D4B8",
        )

        tunnel_length = 0.92
        tunnel_radius = 0.43
        tunnel_x = x - 0.42
        tunnel_y = 4.15
        tunnel_z = z + 0.02 - tunnel_length / 2
        self.add_cat_accessory_part(
            create_open_tunnel_mesh(
                length=tunnel_length,
                outer_radius=tunnel_radius,
            ),
            (tunnel_x, tunnel_y, tunnel_z),
            (1, 1, 1),
            "#B58D5E",
        )
        for slat_index in range(16):
            angle = 2 * math.pi * slat_index / 16
            self.add_cat_accessory_part(
                "cube",
                (
                    tunnel_x + tunnel_radius * math.cos(angle),
                    tunnel_y + tunnel_radius * math.sin(angle),
                    tunnel_z + tunnel_length / 2,
                ),
                (0.075, 0.055, tunnel_length * 0.84),
                ("#D2B586", "#C5A576", "#DCC69F")[slat_index % 3],
                rotation=(0, 0, math.degrees(angle) + 90),
            )
        for end_z in (tunnel_z, tunnel_z + tunnel_length):
            self.add_cat_accessory_part(
                create_torus_mesh(0.385, 0.045),
                (tunnel_x, tunnel_y, end_z),
                (1, 1, 1),
                "#E0C89E",
                rotation=(90, 0, 0),
            )

        condo_x = x + 0.32
        condo_z = z + 0.18
        condo_width = 1.0
        condo_height = 0.84
        condo_depth = 0.86
        condo_bottom = 4.55
        condo_y = condo_bottom + condo_height / 2
        self.add_cat_accessory_part(
            "cube",
            (condo_x, condo_bottom + 0.04, condo_z),
            (condo_width, 0.08, condo_depth),
            "#D0B48A",
        )
        self.add_cat_accessory_part(
            "cube",
            (condo_x, condo_bottom + condo_height - 0.04, condo_z),
            (condo_width, 0.08, condo_depth),
            "#D0B48A",
        )
        self.add_cat_accessory_part(
            "cube",
            (condo_x, condo_y, condo_z + condo_depth / 2 - 0.04),
            (condo_width, condo_height - 0.16, 0.08),
            "#C5A477",
        )
        self.add_cat_accessory_part(
            "cube",
            (condo_x + condo_width / 2 - 0.04, condo_y, condo_z),
            (0.08, condo_height - 0.16, condo_depth - 0.16),
            "#C5A477",
        )
        self.add_cat_accessory_part(
            create_square_panel_with_circular_hole_mesh(
                condo_depth - 0.12,
                condo_height - 0.12,
                0.19,
            ),
            (condo_x - condo_width / 2 + 0.04, condo_y, condo_z),
            (1, 1, 1),
            "#D0B48A",
            rotation=(0, -90, 0),
        )
        front_z = condo_z - condo_depth / 2
        self.add_cat_accessory_part(
            create_square_panel_with_circular_hole_mesh(
                condo_width - 0.08,
                condo_height - 0.08,
                0.22,
            ),
            (condo_x, condo_y, front_z),
            (1, 1, 1),
            "#DCC69F",
        )
        self.add_cat_accessory_part(
            "sphere",
            (condo_x, condo_y, condo_z + condo_depth / 2 - 0.075),
            (0.36, 0.36, 0.025),
            "#57473A",
        )
        self.add_cat_accessory_part(
            "sphere",
            (
                condo_x + condo_width / 2 - 0.075,
                condo_y,
                condo_z,
            ),
            (0.025, 0.34, 0.34),
            "#57473A",
        )
        self.add_cat_accessory_part(
            create_torus_mesh(0.22, 0.025),
            (condo_x, condo_y, front_z - 0.025),
            (1, 1, 1),
            "#E8D3AF",
            rotation=(90, 0, 0),
        )
        self.add_cat_accessory_part(
            create_torus_mesh(0.19, 0.022),
            (condo_x - condo_width / 2 - 0.025, condo_y, condo_z),
            (1, 1, 1),
            "#E8D3AF",
            rotation=(0, 0, 90),
        )

        hammock_x = x - 0.12
        hammock_z = z - 0.38
        hammock_y = 3.35
        self.add_cat_accessory_part(
            create_hammock_mesh(1.05, 0.66, 0.32),
            (hammock_x, hammock_y, hammock_z),
            (1, 1, 1),
            "#D7C6A8",
        )
        for offset_z in (-0.31, 0.31):
            self.add_cat_accessory_part(
                Cylinder(resolution=16),
                (
                    hammock_x + 0.525,
                    hammock_y,
                    hammock_z + offset_z,
                ),
                (0.055, 1.05, 0.055),
                "#C8A97A",
                rotation=(0, 0, 90),
            )
        for offset_x in (-0.54, 0.54):
            self.add_cat_accessory_part(
                Cylinder(resolution=12),
                (hammock_x + offset_x, hammock_y - 0.4, hammock_z),
                (0.035, 0.43, 0.035),
                "#D9C6A4",
            )

        for step_x, step_z, bottom_y, width, depth in (
            (x + 1.05, z - 0.44, 0.88, 0.9, 0.67),
            (x + 1.05, z - 0.08, 1.66, 0.84, 0.65),
            (x + 1.3, z + 0.3, 2.48, 0.72, 0.62),
            (x + 1.05, z + 0.28, 3.34, 0.78, 0.64),
            (x + 1.05, z - 0.3, 4.15, 0.76, 0.62),
            (x + 1.05, z + 0.08, 4.96, 0.72, 0.6),
            (x + 1.05, z + 0.38, 5.77, 0.7, 0.58),
            (x + 1.05, z + 0.02, 6.58, 0.68, 0.56),
            (x + 1.05, z - 0.34, 7.36, 0.68, 0.56),
        ):
            self.add_cat_tower_platform(
                step_x,
                step_z,
                bottom_y,
                width,
                depth,
                "#D8C5A5",
            )

        top_x = x
        top_z = z + 0.2
        top_bottom = 7.86
        top_width = 2.4
        top_depth = 1.15
        self.add_cat_tower_platform(
            top_x,
            top_z,
            top_bottom,
            top_width,
            top_depth,
            "#E7D7BC",
        )
        dome = self.add_cat_accessory_part(
            create_glass_hemisphere_mesh(0.56),
            (top_x, top_bottom, top_z),
            (1, 1, 1),
            "#A9D9E7",
        )
        dome.alpha = 0.34
        self.add_cat_accessory_part(
            create_torus_mesh(0.56, 0.025),
            (top_x, top_bottom, top_z),
            (1, 1, 1),
            "#D4E8E8",
        ).alpha = 0.6

        rail_base_y = top_bottom + 0.14
        front_rail_z = top_z - top_depth / 2 + 0.09
        back_rail_z = top_z + top_depth / 2 - 0.09
        for rail_z in (front_rail_z, back_rail_z):
            for offset_x in (-0.98, -0.65, -0.32, 0, 0.32, 0.65, 0.98):
                self.add_cat_accessory_part(
                    Cylinder(resolution=10),
                    (top_x + offset_x, rail_base_y, rail_z),
                    (0.045, 0.32, 0.045),
                    "#C7A77B",
                )
            self.add_cat_accessory_part(
                "cube",
                (top_x, rail_base_y + 0.32, rail_z),
                (top_width - 0.12, 0.045, 0.05),
                "#D9C29D",
            )
        for rail_x in (
            top_x - top_width / 2 + 0.08,
            top_x + top_width / 2 - 0.08,
        ):
            for offset_z in (-0.28, 0, 0.28):
                self.add_cat_accessory_part(
                    Cylinder(resolution=10),
                    (rail_x, rail_base_y, top_z + offset_z),
                    (0.045, 0.32, 0.045),
                    "#C7A77B",
                )
            self.add_cat_accessory_part(
                "cube",
                (rail_x, rail_base_y + 0.32, top_z),
                (0.05, 0.045, top_depth - 0.16),
                "#D9C29D",
            )

        toy_x = top_x - 0.88
        toy_z = front_rail_z
        self.add_cat_accessory_part(
            Cylinder(resolution=12),
            (toy_x, top_bottom - 0.25, toy_z),
            (0.018, 0.25, 0.018),
            "#B89A73",
        )
        self.add_cat_accessory_part(
            "sphere",
            (toy_x, top_bottom - 0.34, toy_z),
            (0.19, 0.19, 0.19),
            "#D88E91",
        )

    def add_cat_part(
        self,
        model,
        position,
        scale,
        color_key=None,
        color_hex=None,
        parent=None,
        rotation=(0, 0, 0),
        shader=lit_with_shadows_shader,
    ):
        part_color = color.hex(
            self.colors[color_key] if color_key else color_hex,
        )
        part = Entity(
            parent=parent or self.cat_root,
            model=model,
            position=position,
            scale=scale,
            rotation=rotation,
            color=part_color,
            shader=shader,
        )
        part.alpha = 1
        part.model.setTransparency(TransparencyAttrib.MNone)
        if isinstance(model, Mesh):
            part.model.setTwoSided(True)
        if color_key:
            self.color_parts[color_key].append(part)
        return part

    def build_cat(self):
        self.cat_root = Entity(
            position=(1.15, self.cat_floor_y, 0.25),
            scale=self.cat_base_scale,
            rotation=(0, self.initial_cat_rotation, 0),
        )

        self.body_surface_center = np.asarray((0, 0.5, 0.18))
        self.body_surface_radii = np.asarray((0.34, 0.27, 0.48))
        for x, y, z, scale, phase in (
            (-0.19, 0.28, -0.22, (0.18, 0.34, 0.18), 0),
            (0.19, 0.28, -0.22, (0.18, 0.34, 0.18), math.pi),
            (-0.19, 0.28, 0.52, (0.18, 0.34, 0.18), math.pi),
            (0.19, 0.28, 0.52, (0.18, 0.34, 0.18), 0),
        ):
            leg = Entity(parent=self.cat_root, position=(x, y, z))
            self.add_cat_part(
                "sphere",
                (0, -0.06, 0),
                scale,
                "fur",
                parent=leg,
            )
            self.add_cat_part(
                "sphere",
                (0, -0.25, -0.09 if z < 0 and x < 0 else -0.035),
                (0.22, 0.12, 0.25),
                "fur",
                parent=leg,
            )
            self.legs.append((leg, phase))
        self.add_cat_part(
            "sphere",
            tuple(self.body_surface_center),
            tuple(self.body_surface_radii * 2),
            "fur",
        )
        self.add_cat_part(
            "sphere",
            (0, 0.48, -0.255),
            (0.48, 0.48, 0.09),
            color_hex="#FFFDFB",
        )
        for side in (-1, 1):
            self.add_cat_part(
                "sphere",
                (side * 0.18, 0.49, -0.14),
                (0.28, 0.34, 0.32),
                "fur",
            )
        tail_points = (
            (0, 0.34, 0.58),
            (-0.06, 0.27, 0.77),
            (-0.18, 0.2, 0.98),
            (-0.34, 0.15, 1.18),
            (-0.48, 0.14, 1.34),
        )
        tail_base = tail_points[0]
        relative_tail_points = tuple(
            tuple(value - origin for value, origin in zip(point, tail_base))
            for point in tail_points
        )
        self.tail_root = Entity(
            parent=self.cat_root,
            position=tail_base,
        )
        self.add_cat_part(
            create_curved_tail_mesh(relative_tail_points),
            (0, 0, 0),
            (1, 1, 1),
            "fur",
            parent=self.tail_root,
        )
        self.add_cat_part(
            "sphere",
            relative_tail_points[-1],
            (0.18, 0.18, 0.18),
            "fur",
            parent=self.tail_root,
        )

        head_center = (0, 0.76, -0.28)
        self.head = Entity(
            parent=self.cat_root,
            position=head_center,
            rotation_x=self.head_base_pitch,
        )
        self.head.collider = SphereCollider(self.head, radius=0.38)
        self.add_cat_part(
            "sphere", (0, 0, 0), (0.78, 0.72, 0.68), "fur", parent=self.head,
        )
        for side in (-1, 1):
            self.add_cat_part(
                "sphere",
                (side * 0.27, -0.13, -0.08),
                (0.24, 0.23, 0.22),
                "fur",
                parent=self.head,
            )
            self.add_cat_part(
                "sphere",
                (side * 0.24, 0.32, -0.015),
                (0.27, 0.38, 0.2),
                "fur",
                parent=self.head,
                rotation=(4, 0, -side * 16),
            )
            self.add_cat_part(
                "sphere",
                (side * 0.24, 0.32, -0.132),
                (0.16, 0.25, 0.055),
                "inner_ear",
                parent=self.head,
                rotation=(4, 0, -side * 16),
            )
            self.add_cat_part(
                "sphere",
                (side * 0.15, 0.04, -0.31),
                (0.19, 0.23, 0.09),
                color_hex="#FFF8EC",
                parent=self.head,
            )
            self.add_cat_part(
                "sphere",
                (side * 0.15, 0.04, -0.365),
                (0.13, 0.17, 0.06),
                color_key="eye",
                parent=self.head,
            )
            pupil = self.add_cat_part(
                "sphere",
                (side * 0.15, 0.04, -0.405),
                (0.065, 0.13, 0.035),
                color_key="pupil",
                parent=self.head,
            )
            pupil.base_pupil_scale = (0.065, 0.13, 0.035)
            self.pupils.append(pupil)
            self.add_cat_part(
                "sphere",
                (side * 0.15 - side * 0.035, 0.09, -0.438),
                (0.035, 0.045, 0.018),
                color_hex="#FFFFFF",
                parent=self.head,
            )
            self.add_cat_part(
                "sphere",
                (side * 0.075, -0.15, -0.31),
                (0.16, 0.11, 0.1),
                color_hex="#FFFDFB",
                parent=self.head,
            )
            self.add_cat_part(
                "sphere",
                (side * 0.17, -0.15, -0.397),
                (0.012, 0.012, 0.008),
                color_hex="#8B6557",
                parent=self.head,
            )
            self.add_cat_part(
                "cube",
                (side * 0.032, -0.205, -0.397),
                (0.07, 0.012, 0.006),
                color_hex="#704B4B",
                parent=self.head,
                rotation=(0, 0, side * 20),
            )
        self.add_cat_part(
            Cone(resolution=24),
            (0, -0.105, -0.405),
            (0.09, 0.075, 0.055),
            color_key="nose",
            parent=self.head,
            rotation=(-90, 0, 0),
        )
        self.add_cat_part(
            "sphere",
            (0, -0.075, -0.355),
            (0.14, 0.28, 0.045),
            color_hex="#FFFDFB",
            parent=self.head,
        )
        for side in (-1, 1):
            for index, offset in enumerate((0.0, 0.055, -0.055)):
                start = (side * 0.24, -0.15 + offset, -0.34)
                middle = (side * 0.37, -0.15 + offset * 1.5, -0.35)
                end = (side * (0.52 + index * 0.015), -0.15 + offset * 2, -0.36)
                whisker = create_curved_tail_mesh(
                    (start, middle, end),
                    radius=0.004,
                    segments=6,
                )
                self.add_cat_part(
                    whisker,
                    (0, 0, 0),
                    (1, 1, 1),
                    color_hex="#F4F0EA",
                    parent=self.head,
                )

    def build_ui(self):
        self.editor_ui = Entity(parent=camera.ui)
        Entity(
            parent=self.editor_ui,
            model="quad",
            position=(-0.56, 0, 0.08),
            scale=(0.55, 0.98),
            color=color.hex("#FFFDF8"),
            shader=unlit_shader,
        )
        Text(
            parent=self.editor_ui,
            text="고양이 꾸미기 3D",
            position=(-0.8, 0.43, -0.04),
            scale=1.0,
            color=color.hex("#1C1715"),
        )
        Text(
            parent=self.editor_ui,
            text="색상 선택 (버튼 클릭)",
            position=(-0.8, 0.34, -0.04),
            scale=0.7,
            color=color.hex("#302A26"),
        )

        color_rows = (
            ("fur", "털", 0.265),
            ("eye", "눈", 0.195),
            ("pupil", "동공", 0.125),
            ("nose", "코", 0.055),
        )
        for key, label, y in color_rows:
            Text(
                parent=self.editor_ui,
                text=label,
                position=(-0.8, y, -0.04),
                scale=0.78,
                color=color.hex("#292421"),
            )
            self.color_swatches[key] = Entity(
                parent=self.editor_ui,
                model="quad",
                position=(-0.55, y, -0.02),
                scale=(0.08, 0.043),
                color=color.hex(self.colors[key]),
                shader=unlit_shader,
            )
            self.add_button(
                "선택", (-0.36, y), (0.14, 0.043),
                lambda selected=key: self.choose_color(selected),
            )

        self.pupil_button = self.add_button(
            "", (-0.56, -0.035), (0.46, 0.047), self.cycle_pupil_shape,
        )
        self.pattern_button = self.add_button(
            "", (-0.56, -0.105), (0.46, 0.047), self.cycle_pattern,
        )
        self.random_button = self.add_button(
            "랜덤 고양이", (-0.56, -0.2), (0.46, 0.052),
            self.randomize, "#5C9EAD",
        )
        self.save_button = self.add_button(
            "이미지 저장 (PNG)", (-0.56, -0.275), (0.46, 0.052),
            self.save_image, "#DB8A73",
        )
        self.next_page_button = self.add_button(
            "고양이 저장 후 다음 화면", (-0.56, -0.345), (0.46, 0.052),
            self.save_cat_and_continue, "#E6AFC4",
        )
        self.status_text = Text(
            parent=self.editor_ui,
            text="머리에 마우스를 올리고 움직여 쓰다듬어 보세요",
            position=(-0.8, -0.43, -0.04),
            scale=0.4,
            color=color.hex("#665F57"),
        )
        self.rotation_text = Text(
            parent=self.editor_ui,
            text="회전: {}° (좌우 드래그)".format(self.initial_cat_rotation),
            position=(0.19, -0.34, -0.04),
            scale=0.62,
            color=color.hex("#4B4547"),
        )
        self.rotation_slider = Slider(
            parent=self.editor_ui,
            min=0,
            max=360,
            default=self.initial_cat_rotation,
            height=0.018,
            dynamic=True,
            bar_color=color.hex("#D8B89A"),
            position=(0.2, -0.43, -0.02),
            scale=(1.2, 1, 1),
        )
        self.rotation_slider.knob.color = color.hex("#A66E45")
        self.rotation_slider.on_value_changed = self.rotate_cat
        self.care_page = Entity(parent=camera.ui, enabled=False)
        Entity(
            parent=self.care_page,
            model="quad",
            position=(0.42, -0.012, 0.1),
            scale=(1.19, 0.94),
            color=color.hex("#D8CDBD"),
            shader=unlit_shader,
        )
        Entity(
            parent=self.care_page,
            model="quad",
            position=(0.4, 0, 0.08),
            scale=(1.19, 0.94),
            color=color.hex("#FFF9E9"),
            shader=unlit_shader,
        )
        for line_index in range(9):
            Entity(
                parent=self.care_page,
                model="quad",
                position=(0.4, 0.25 - line_index * 0.07, 0.04),
                scale=(1.1, 0.002),
                color=color.hex("#DCE7EA"),
                shader=unlit_shader,
            )
        Entity(
            parent=self.care_page,
            model="quad",
            position=(-0.1, -0.015, 0.035),
            scale=(0.003, 0.7),
            color=color.hex("#E9B6AD"),
            shader=unlit_shader,
        )
        for hole_index in range(9):
            Entity(
                parent=self.care_page,
                model="sphere",
                position=(-0.14 + hole_index * 0.135, 0.43, 0.015),
                scale=(0.018, 0.018, 0.01),
                color=color.hex("#C7B79E"),
                shader=unlit_shader,
            )
        Text(
            parent=self.care_page,
            text="고양이 돌봄 노트",
            position=(-0.02, 0.36, -0.04),
            scale=1.45,
            color=color.hex("#352820"),
        )
        Text(
            parent=self.care_page,
            text="할 일을 예약하면 고양이가 알려줘요",
            position=(-0.02, 0.27, -0.04),
            scale=0.78,
            color=color.hex("#55483E"),
        )
        self.schedule_tabs = {}
        tab_specs = (
            ("daily", "하루", 0.05),
            ("weekly", "일주일", 0.4),
            ("monthly", "한 달", 0.75),
        )
        for page_id, label, x in tab_specs:
            button = Button(
                parent=self.care_page,
                text=label,
                position=(x, 0.18, -0.02),
                scale=(0.28, 0.055),
                color=color.hex("#EADCCD"),
                text_color=color.hex("#493D43"),
                highlight_color=color.hex("#D99AAF"),
                pressed_scale=1,
            )
            button.on_click = (
                lambda selected=page_id: self.show_schedule_page(selected)
            )
            self.schedule_tabs[page_id] = button

        page_specs = (
            ("daily", ("feeding", "water", "litter_clean", "play"),
             (0.08, -0.05, -0.18, -0.31)),
            ("weekly", ("brushing", "tooth_brushing"), (0.08, -0.18)),
            ("monthly", ("nails_ears", "litter_full", "health_check"),
             (0.08, -0.12, -0.3)),
        )
        self.schedule_page_panels = {}
        self.schedule_summary_labels = {}
        for page_id, task_ids, row_positions in page_specs:
            page_panel = Entity(
                parent=self.care_page,
                enabled=page_id == self.current_schedule_page,
            )
            self.schedule_page_panels[page_id] = page_panel
            for task_id, row_y in zip(task_ids, row_positions):
                task = CARE_TASKS[task_id]
                Text(
                    parent=page_panel,
                    text=task["name"],
                    position=(-0.04, row_y, -0.04),
                    scale=0.74,
                    color=color.hex("#302923"),
                )
                summary = Text(
                    parent=page_panel,
                    text="",
                    position=(-0.04, row_y - 0.055, -0.04),
                    scale=0.48,
                    color=color.hex("#65564A"),
                )
                self.schedule_summary_labels[task_id] = summary
                settings_button = Button(
                    parent=page_panel,
                    text="일정 설정",
                    position=(0.8, row_y - 0.02, -0.02),
                    scale=(0.26, 0.052),
                    color=color.hex("#E6AFC4"),
                    text_color=color.hex("#493D43"),
                    highlight_color=color.hex("#D99AAF"),
                    pressed_scale=1,
                )
                settings_button.on_click = (
                    lambda selected=task_id: self.configure_task(selected)
                )
        self.care_back_button = Button(
            parent=self.care_page,
            text="꾸미기로 돌아가기",
            position=(0.4, -0.44, -0.02),
            scale=(0.38, 0.06),
            color=color.hex("#E6AFC4"),
            text_color=color.hex("#493D43"),
            highlight_color=color.hex("#D99AAF"),
            pressed_scale=1,
        )
        self.care_back_button.on_click = self.return_to_editor
        self.reminder_popup = Entity(parent=camera.ui, enabled=False)
        Entity(
            parent=self.reminder_popup,
            model="quad",
            position=(0, 0.43, 0.08),
            scale=(1.1, 0.09),
            color=color.hex("#FFF9E9"),
            shader=unlit_shader,
        )
        self.reminder_text = Text(
            parent=self.reminder_popup,
            text="",
            position=(-0.5, 0.42, -0.04),
            scale=0.7,
            color=color.hex("#352820"),
        )
        self.show_schedule_page(self.current_schedule_page)
        self.update_style_controls()

    def show_schedule_page(self, page_id):
        if page_id not in self.schedule_page_panels:
            raise ValueError("Unknown care schedule page: {}".format(page_id))
        self.current_schedule_page = page_id
        for selected_page, page_panel in self.schedule_page_panels.items():
            page_panel.enabled = selected_page == page_id
        for selected_page, button in self.schedule_tabs.items():
            button.color = color.hex(
                "#D99AAF" if selected_page == page_id else "#EADCCD",
            )
        self.refresh_schedule_summaries()

    def refresh_schedule_summaries(self):
        for task_id, label in self.schedule_summary_labels.items():
            task = CARE_TASKS[task_id]
            schedule = self.schedules.get(task_id)
            if schedule is None:
                summary = "{} · 일정 미설정".format(task["frequency"])
            elif schedule["kind"] == "daily":
                summary = "{} · {}".format(
                    task["frequency"],
                    ", ".join(schedule["times"]),
                )
            elif schedule["kind"] == "weekly":
                weekdays = ", ".join(
                    WEEKDAY_NAMES[day] for day in schedule["weekdays"]
                )
                summary = "{} · {} {}".format(
                    task["frequency"], weekdays, schedule["time"],
                )
            elif schedule["kind"] == "interval":
                summary = "매 {}주 · {} {}".format(
                    schedule["interval_weeks"],
                    schedule["start_date"],
                    schedule["time"],
                )
            else:
                summary = "매년 · {} {}".format(
                    schedule["date"], schedule["time"],
                )
            label.text = summary

    def load_schedules(self):
        if not SCHEDULE_PATH.exists():
            return {}
        try:
            stored_data = json.loads(
                SCHEDULE_PATH.read_text(encoding="utf-8"),
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                "일정 파일 형식이 올바르지 않습니다: {}".format(SCHEDULE_PATH),
            ) from error
        if (
            not isinstance(stored_data, dict)
            or stored_data.get("version") != 1
            or not isinstance(stored_data.get("tasks"), dict)
        ):
            raise ValueError(
                "일정 파일 구조가 올바르지 않습니다: {}".format(SCHEDULE_PATH),
            )

        schedules = {}
        for task_id, schedule in stored_data["tasks"].items():
            if task_id not in CARE_TASKS:
                raise ValueError(
                    "알 수 없는 돌봄 일정 항목입니다: {}".format(task_id),
                )
            schedules[task_id] = self.validate_schedule(task_id, schedule)
        return schedules

    def validate_schedule(self, task_id, schedule):
        task = CARE_TASKS[task_id]
        if not isinstance(schedule, dict) or schedule.get("kind") != task["kind"]:
            raise ValueError(
                "일정 설정이 올바르지 않습니다: {}".format(task["name"]),
            )
        last_occurrence = schedule.get("last_occurrence", "")
        if not isinstance(last_occurrence, str):
            raise ValueError("알림 기록이 올바르지 않습니다: {}".format(task["name"]))

        if task["kind"] == "daily":
            times = schedule.get("times")
            if not isinstance(times, list) or not all(
                isinstance(value, str) for value in times
            ):
                raise ValueError("시간 목록이 올바르지 않습니다: {}".format(task["name"]))
            return {
                "kind": "daily",
                "times": self.parse_times(", ".join(times), task_id),
                "last_occurrence": last_occurrence,
            }

        time_value = self.parse_time_value(schedule.get("time"))
        if task["kind"] == "weekly":
            weekdays = schedule.get("weekdays")
            if (
                not isinstance(weekdays, list)
                or not all(type(day) is int and 0 <= day < 7 for day in weekdays)
                or len(set(weekdays)) != len(weekdays)
                or not task["min_count"] <= len(weekdays) <= task["max_count"]
            ):
                raise ValueError(
                    "요일 설정이 올바르지 않습니다: {}".format(task["name"]),
                )
            return {
                "kind": "weekly",
                "weekdays": sorted(weekdays),
                "time": time_value,
                "last_occurrence": last_occurrence,
            }

        if task["kind"] == "interval":
            interval_weeks = schedule.get("interval_weeks")
            if (
                type(interval_weeks) is not int
                or not task["min_weeks"] <= interval_weeks <= task["max_weeks"]
            ):
                raise ValueError(
                    "반복 주기가 올바르지 않습니다: {}".format(task["name"]),
                )
            start_date = self.parse_date_value(schedule.get("start_date"))
            return {
                "kind": "interval",
                "interval_weeks": interval_weeks,
                "start_date": start_date,
                "time": time_value,
                "last_occurrence": last_occurrence,
            }

        return {
            "kind": "yearly",
            "date": self.parse_date_value(schedule.get("date")),
            "time": time_value,
            "last_occurrence": last_occurrence,
        }

    def save_schedules(self):
        temporary_path = SCHEDULE_PATH.with_suffix(".tmp")
        try:
            APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(
                    {"version": 1, "tasks": self.schedules},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(temporary_path, SCHEDULE_PATH)
        finally:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass

    def parse_time_value(self, value):
        if not isinstance(value, str):
            raise ValueError("시간은 24시간제 HH:MM 형식으로 입력하세요.")
        value = value.strip()
        try:
            parsed_time = datetime.strptime(value, "%H:%M")
        except ValueError as error:
            raise ValueError(
                "시간은 24시간제 HH:MM 형식으로 입력하세요.",
            ) from error
        if parsed_time.strftime("%H:%M") != value:
            raise ValueError("시간은 08:30처럼 두 자리 HH:MM 형식으로 입력하세요.")
        return value

    def parse_date_value(self, value):
        if not isinstance(value, str):
            raise ValueError("날짜는 YYYY-MM-DD 형식으로 입력하세요.")
        value = value.strip()
        try:
            parsed_date = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(
                "날짜는 YYYY-MM-DD 형식으로 입력하세요.",
            ) from error
        if parsed_date.isoformat() != value:
            raise ValueError("날짜는 YYYY-MM-DD 형식으로 입력하세요.")
        return value

    def parse_times(self, value, task_id):
        task = CARE_TASKS[task_id]
        times = [entry.strip() for entry in value.split(",")]
        if not times or any(not entry for entry in times):
            raise ValueError("알림 시간을 쉼표로 구분해 입력하세요.")
        if len(set(times)) != len(times):
            raise ValueError("같은 시간은 한 번만 입력하세요.")
        times = sorted(self.parse_time_value(entry) for entry in times)
        if len(times) < task["min_count"]:
            raise ValueError(
                "{} 일정은 하루 최소 {}회가 필요합니다.".format(
                    task["name"], task["min_count"],
                ),
            )
        if task["max_count"] is not None and len(times) > task["max_count"]:
            raise ValueError(
                "{} 일정은 하루 최대 {}회까지 설정할 수 있습니다.".format(
                    task["name"], task["max_count"],
                ),
            )
        return times

    def parse_weekdays(self, value, task_id):
        task = CARE_TASKS[task_id]
        names = [entry.strip() for entry in value.split(",")]
        if not names or any(name not in WEEKDAY_INDEX for name in names):
            raise ValueError("요일은 월, 수, 금처럼 쉼표로 구분해 입력하세요.")
        weekdays = [WEEKDAY_INDEX[name] for name in names]
        if len(set(weekdays)) != len(weekdays):
            raise ValueError("같은 요일은 한 번만 입력하세요.")
        if not task["min_count"] <= len(weekdays) <= task["max_count"]:
            raise ValueError(
                "{} 일정은 주 {}~{}회로 설정하세요.".format(
                    task["name"], task["min_count"], task["max_count"],
                ),
            )
        return sorted(weekdays)

    def save_task_schedule(self, task_id, schedule):
        previous_schedule = self.schedules.get(task_id)
        self.schedules[task_id] = schedule
        try:
            self.save_schedules()
        except OSError as error:
            if previous_schedule is None:
                del self.schedules[task_id]
            else:
                self.schedules[task_id] = previous_schedule
            messagebox.showerror(
                "일정 저장 실패",
                "일정을 저장하지 못했습니다:\n{}".format(error),
            )
            return
        self.refresh_schedule_summaries()
        self.status_text.text = "일정을 저장했습니다."

    def configure_task(self, task_id):
        task = CARE_TASKS[task_id]
        previous_schedule = self.schedules.get(task_id, {})
        schedule = {"kind": task["kind"], "last_occurrence": ""}
        try:
            if task["kind"] == "daily":
                old_times = previous_schedule.get("times", [])
                value = simpledialog.askstring(
                    "{} 시간 설정".format(task["name"]),
                    "알림 시간을 쉼표로 구분해 입력하세요.\n"
                    "예: 08:00, 13:00, 20:00",
                    initialvalue=", ".join(old_times) or None,
                )
                if value is None:
                    return
                schedule["times"] = self.parse_times(value, task_id)
            elif task["kind"] == "weekly":
                old_weekdays = previous_schedule.get("weekdays", [])
                weekday_value = simpledialog.askstring(
                    "{} 요일 설정".format(task["name"]),
                    "알림 요일을 쉼표로 구분해 입력하세요.\n"
                    "예: 월, 수, 금 (주 2~3회)",
                    initialvalue=", ".join(
                        WEEKDAY_NAMES[day] for day in old_weekdays
                    ) or None,
                )
                if weekday_value is None:
                    return
                weekdays = self.parse_weekdays(weekday_value, task_id)
                time_value = simpledialog.askstring(
                    "{} 시간 설정".format(task["name"]),
                    "선택한 요일에 알릴 시간을 HH:MM으로 입력하세요.",
                    initialvalue=previous_schedule.get("time"),
                )
                if time_value is None:
                    return
                schedule.update(
                    weekdays=weekdays,
                    time=self.parse_time_value(time_value),
                )
            elif task["kind"] == "interval":
                interval_weeks = simpledialog.askinteger(
                    "{} 반복 주기".format(task["name"]),
                    "{}~{}주 중 반복할 주 수를 입력하세요.".format(
                        task["min_weeks"], task["max_weeks"],
                    ),
                    initialvalue=previous_schedule.get(
                        "interval_weeks", task["min_weeks"],
                    ),
                    minvalue=task["min_weeks"],
                    maxvalue=task["max_weeks"],
                )
                if interval_weeks is None:
                    return
                start_date = simpledialog.askstring(
                    "{} 시작 날짜".format(task["name"]),
                    "첫 알림 날짜를 YYYY-MM-DD 형식으로 입력하세요.",
                    initialvalue=previous_schedule.get(
                        "start_date", date.today().isoformat(),
                    ),
                )
                if start_date is None:
                    return
                time_value = simpledialog.askstring(
                    "{} 시간 설정".format(task["name"]),
                    "알릴 시간을 HH:MM으로 입력하세요.",
                    initialvalue=previous_schedule.get("time"),
                )
                if time_value is None:
                    return
                schedule.update(
                    interval_weeks=interval_weeks,
                    start_date=self.parse_date_value(start_date),
                    time=self.parse_time_value(time_value),
                )
            else:
                date_value = simpledialog.askstring(
                    "{} 날짜 설정".format(task["name"]),
                    "검진 날짜를 YYYY-MM-DD 형식으로 입력하세요.",
                    initialvalue=previous_schedule.get(
                        "date", date.today().isoformat(),
                    ),
                )
                if date_value is None:
                    return
                time_value = simpledialog.askstring(
                    "{} 시간 설정".format(task["name"]),
                    "알릴 시간을 HH:MM으로 입력하세요.",
                    initialvalue=previous_schedule.get("time"),
                )
                if time_value is None:
                    return
                schedule.update(
                    date=self.parse_date_value(date_value),
                    time=self.parse_time_value(time_value),
                )
        except ValueError as error:
            messagebox.showerror("일정 입력 확인", str(error))
            return
        self.save_task_schedule(task_id, schedule)

    def due_occurrence(self, schedule, now):
        current_time = now.strftime("%H:%M")
        kind = schedule["kind"]
        if kind == "daily" and current_time in schedule["times"]:
            return "{} {}".format(now.date().isoformat(), current_time)
        if (
            kind == "weekly"
            and now.weekday() in schedule["weekdays"]
            and current_time == schedule["time"]
        ):
            return "{} {}".format(now.date().isoformat(), current_time)
        if kind == "interval" and current_time == schedule["time"]:
            start_date = date.fromisoformat(schedule["start_date"])
            elapsed_days = (now.date() - start_date).days
            interval_days = schedule["interval_weeks"] * 7
            if elapsed_days >= 0 and elapsed_days % interval_days == 0:
                return "{} {}".format(now.date().isoformat(), current_time)
        if kind == "yearly" and current_time == schedule["time"]:
            scheduled_date = date.fromisoformat(schedule["date"])
            if (now.month, now.day) == (
                scheduled_date.month, scheduled_date.day,
            ):
                return "{} {}".format(now.date().isoformat(), current_time)
        return None

    def check_scheduled_reminders(self, now):
        due_tasks = []
        for task_id, schedule in self.schedules.items():
            occurrence = self.due_occurrence(schedule, now)
            if occurrence and occurrence != schedule["last_occurrence"]:
                schedule["last_occurrence"] = occurrence
                due_tasks.append(task_id)
        if not due_tasks:
            return

        try:
            self.save_schedules()
        except OSError as error:
            self.status_text.text = "알림 기록을 저장하지 못했습니다: {}".format(
                error,
            )

        for task_id in due_tasks:
            message = "{} 할 시간이에요!".format(CARE_TASKS[task_id]["name"])
            self.queue_in_app_reminder(message)
            try:
                notification = Notification(
                    app_id="Cat Care Reminder",
                    title="고양이 돌봄 알림",
                    msg=message,
                    duration="long",
                )
                notification.set_audio(audio.Default, loop=False)
                notification.show()
            except OSError as error:
                self.status_text.text = "Windows 알림을 띄우지 못했습니다: {}".format(
                    error,
                )

    def queue_in_app_reminder(self, message):
        self.notification_queue.append(message)
        self.show_next_reminder()

    def show_next_reminder(self):
        if self.reminder_popup.enabled or not self.notification_queue:
            return
        message = self.notification_queue.pop(0)
        self.reminder_text.text = "고양이 알림: " + message
        self.reminder_popup.enabled = True
        self.reminder_hide_at = datetime.now() + timedelta(seconds=10)

    def return_to_editor(self):
        self.care_page.enabled = False
        self.editor_ui.enabled = True
        camera.position = self.editor_camera_position
        camera.rotation = self.editor_camera_rotation

    def save_cat_and_continue(self):
        self.status_text.text = "저장한 고양이와 돌봄 일정을 확인하세요."
        self.editor_camera_position = tuple(camera.position)
        self.editor_camera_rotation = tuple(camera.rotation)
        camera.position = (
            self.editor_camera_position[0] + 5.5,
            self.editor_camera_position[1],
            self.editor_camera_position[2],
        )
        camera.look_at((5.7, 2, 1.4))
        self.editor_ui.enabled = False
        self.care_page.enabled = True

    def rotate_cat(self):
        angle = self.rotation_slider.value
        self.cat_root.rotation_y = angle
        self.rotation_text.text = "회전: {}° (좌우 드래그)".format(
            int(round(angle)),
        )

    def input(self, key):
        if key == "left mouse down":
            self.rotation_drag_active = (
                mouse.position.x > -0.25
                and mouse.position.y > -0.24
                and not self.is_ui_entity(mouse.hovered_entity)
            )
        elif key == "left mouse up":
            self.rotation_drag_active = False

    def is_ui_entity(self, entity):
        while entity is not None:
            if entity is self.editor_ui or entity is self.care_page:
                return True
            entity = entity.parent
        return False

    def add_button(self, label, position, scale, action, color_hex="#E6AFC4"):
        button = Button(
            parent=self.editor_ui,
            text=label,
            position=(position[0], position[1], -0.02),
            scale=scale,
            color=color.hex(color_hex),
            text_color=color.hex("#493D43"),
            highlight_color=color.hex("#D99AAF"),
            pressed_scale=1,
        )
        button.on_click = action
        return button

    def choose_color(self, key):
        labels = {
            "fur": "털",
            "eye": "눈",
            "pupil": "동공",
            "nose": "코",
        }
        selected_color = colorchooser.askcolor(
            color=self.colors[key],
            title="{} 색 선택".format(
                labels[key],
            ),
        )[1]
        if selected_color is None:
            return

        self.colors[key] = selected_color.upper()
        self.update_color_parts()
        self.status_text.text = "{} 색상을 적용했습니다.".format(
            labels[key],
        )

    def update_color_parts(self):
        for key, parts in self.color_parts.items():
            part_color = color.hex(self.colors[key])
            for part in parts:
                part.color = part_color
        for key, swatch in self.color_swatches.items():
            swatch.color = color.hex(self.colors[key])

    def cycle_pupil_shape(self):
        index = (self.pupil_shapes.index(self.pupil_shape) + 1) % len(
            self.pupil_shapes,
        )
        self.pupil_shape = self.pupil_shapes[index]
        self.update_pupil_shape()
        self.update_style_controls()

    def update_pupil_shape(self):
        shape_scales = {
            "원본": (1, 1),
            "세로": (0.8, 1.3),
            "둥근": (1.2, 1.0),
            "작은 점": (0.65, 0.65),
        }
        for pupil in self.pupils:
            width_factor, height_factor = shape_scales[self.pupil_shape]
            pupil.scale = (
                pupil.base_pupil_scale[0] * width_factor,
                pupil.base_pupil_scale[1] * height_factor,
                pupil.base_pupil_scale[2],
            )

    def cycle_pattern(self):
        index = (self.patterns.index(self.pattern) + 1) % len(self.patterns)
        self.pattern = self.patterns[index]
        self.apply_pattern()
        self.update_style_controls()

    def apply_pattern(self):
        for part in self.pattern_parts:
            destroy(part)
        self.pattern_parts.clear()

        def add_mark(y, z, width, height, color_hex):
            for side in (-1, 1):
                vertices = [(0, y, z)]
                rings = 5
                segments = 32
                for ring in range(1, rings + 1):
                    radius = ring / rings
                    for segment in range(segments):
                        angle = 2 * math.pi * segment / segments
                        sample_y = y + width * 0.5 * radius * math.cos(angle)
                        sample_z = z + height * 0.5 * radius * math.sin(angle)
                        depths = self.get_body_surface_depths(
                            sample_y, sample_z,
                        )
                        if not depths:
                            raise ValueError(
                                "Pattern mark is outside the cat body",
                            )
                        depth = max(side * value for value in depths)
                        vertices.append(
                            (side * (depth + 0.002), sample_y, sample_z),
                        )

                center_depths = self.get_body_surface_depths(y, z)
                if not center_depths:
                    raise ValueError("Pattern mark is outside the cat body")
                center_depth = max(side * value for value in center_depths)
                vertices[0] = (side * (center_depth + 0.002), y, z)
                triangles = []
                for segment in range(segments):
                    triangles.append(
                        (0, 1 + segment, 1 + (segment + 1) % segments)
                    )
                for ring in range(1, rings):
                    inner_start = 1 + (ring - 1) * segments
                    outer_start = 1 + ring * segments
                    for segment in range(segments):
                        next_segment = (segment + 1) % segments
                        triangles.extend(
                            (
                                (inner_start + segment,
                                 outer_start + segment,
                                 outer_start + next_segment),
                                (inner_start + segment,
                                 outer_start + next_segment,
                                 inner_start + next_segment),
                            )
                        )
                mark_mesh = Mesh(
                    vertices=vertices,
                    triangles=triangles,
                    normals=[(side, 0, 0)] * len(vertices),
                )
                mark_mesh.setTwoSided(True)
                self.pattern_parts.append(
                    self.add_cat_part(
                        mark_mesh,
                        (0, 0, 0),
                        (1, 1, 1),
                        color_hex=color_hex,
                        parent=self.cat_root,
                        shader=unlit_shader,
                    )
                )

        if self.pattern == "줄무늬":
            for z in (-0.02, 0.16, 0.34, 0.5):
                add_mark(0.5, z, 0.15, 0.075, "#707980")
            add_mark(0.58, 0.43, 0.12, 0.12, "#858D93")
            add_mark(0.48, -0.02, 0.12, 0.1, "#858D93")
            for side in (-1, 1):
                for index in range(2):
                    mark = self.add_cat_part(
                        "sphere",
                        (side * (0.055 + index * 0.055), 0.2, -0.3),
                        (0.025, 0.11, 0.012),
                        color_hex="#707980",
                        parent=self.head,
                        rotation=(0, 0, -side * 18),
                    )
                    self.pattern_parts.append(mark)
            center_mark = self.add_cat_part(
                "sphere",
                (0, 0.27, -0.294),
                (0.022, 0.09, 0.012),
                color_hex="#707980",
                parent=self.head,
            )
            self.pattern_parts.append(center_mark)
            for position in (
                (-0.09, -0.07, 0.21),
                (-0.17, -0.14, 0.42),
                (-0.3, -0.19, 0.62),
            ):
                tail_mark = self.add_cat_part(
                    "sphere",
                    position,
                    (0.105, 0.035, 0.105),
                    color_hex="#707980",
                    parent=self.tail_root,
                )
                self.pattern_parts.append(tail_mark)
        elif self.pattern == "점무늬":
            for y, z in (
                (0.45, -0.02), (0.55, 0.16), (0.45, 0.34),
                (0.55, 0.5),
            ):
                add_mark(y, z, 0.06, 0.06, "#707980")
        elif self.pattern == "삼색":
            add_mark(0.57, 0.43, 0.12, 0.16, "#765448")
            add_mark(0.43, -0.04, 0.12, 0.15, "#F0D8B8")

    def get_body_surface_depths(self, y, z):
        relative_x = (
            (y - self.body_surface_center[1]) / self.body_surface_radii[1]
        )
        relative_y = (
            (z - self.body_surface_center[2]) / self.body_surface_radii[2]
        )
        remaining = 1 - relative_x ** 2 - relative_y ** 2
        if remaining < 0:
            return ()
        depth = self.body_surface_radii[0] * math.sqrt(remaining)
        center_depth = self.body_surface_center[0]
        return center_depth - depth, center_depth + depth

    def update_style_controls(self):
        self.pupil_button.text = "동공 모양: {}".format(self.pupil_shape)
        self.pattern_button.text = "무늬: {}".format(self.pattern)

    def randomize(self):
        self.colors["fur"] = random.choice(
            ["#A7ADB2", "#8F989F", "#C0C3C4", "#D7D1C9",
             "#777F86", "#B5A79D", "#E2DDD5"],
        )
        self.colors["eye"] = random.choice(
            ["#B98A55", "#9EAD78", "#6F9EA0", "#C49A59",
             "#879C73", "#A88668"],
        )
        self.colors["pupil"] = random.choice(
            ["#171717", "#263238", "#101010"],
        )
        self.colors["nose"] = random.choice(
            ["#D98991", "#C77C83", "#DBA0A0", "#B97976"],
        )
        self.colors["inner_ear"] = random.choice(
            ["#D9979B", "#E2A6A7", "#C98D91", "#E8B8B8"],
        )
        self.update_color_parts()
        self.pupil_shape = random.choice(self.pupil_shapes)
        self.pattern = random.choice(self.patterns)
        self.update_pupil_shape()
        self.apply_pattern()
        self.update_style_controls()
        self.status_text.text = "새로운 고양이를 만들었습니다."

    def spawn_heart(self):
        position = self.head.world_position + Vec3(
            random.uniform(-0.65, 0.65), 0.95, -0.7,
        )
        heart_color = color.hex(
            random.choice(["#E87592", "#F2A2B0", "#D987A5"]),
        )
        heart = Entity(parent=scene, position=position, scale=0.001)
        for x in (-0.055, 0.055):
            Entity(
                parent=heart, model="sphere",
                position=(x, 0.025, 0), scale=(0.11, 0.11, 0.09),
                color=heart_color, shader=lit_with_shadows_shader,
            )
        Entity(
            parent=heart, model=Cone(resolution=16),
            position=(0, -0.035, 0), rotation=(0, 0, 180),
            scale=(0.21, 0.18, 0.1),
            color=heart_color, shader=lit_with_shadows_shader,
        )
        heart.age = 0.0
        heart.lifetime = 0.95
        heart.base_scale = random.uniform(0.72, 0.98)
        heart.drift = random.uniform(-0.22, 0.22)
        self.heart_particles.append(heart)

    def update_heart_particles(self):
        for heart in self.heart_particles[:]:
            heart.age += time.dt
            progress = min(heart.age / heart.lifetime, 1)
            pop = min(heart.age / 0.16, 1)
            pulse = 1 + math.sin(heart.age * 14) * 0.08
            heart.scale = heart.base_scale * pop * pulse * (1 - progress * 0.55)
            heart.y += time.dt * 0.65
            heart.x += heart.drift * time.dt
            heart.rotation_z += time.dt * 24
            if progress >= 1:
                destroy(heart)
                self.heart_particles.remove(heart)

    def save_image(self):
        output_path = Path(__file__).with_name("cat_room.png")
        saved_path = application.base.screenshot(
            namePrefix=str(output_path),
            defaultFilename=False,
        )
        if saved_path is None:
            self.status_text.text = "이미지를 저장하지 못했습니다."
            return
        self.status_text.text = "이미지를 저장했습니다: {}".format(output_path.name)

    def choose_walk_target(self):
        x_min, x_max, z_min, z_max = self.walk_bounds
        for _ in range(24):
            angle = random.uniform(0, 2 * math.pi)
            distance = random.uniform(1.0, 3.6)
            target_x = min(
                max(self.cat_root.x + math.cos(angle) * distance, x_min),
                x_max,
            )
            target_z = min(
                max(self.cat_root.z + math.sin(angle) * distance, z_min),
                z_max,
            )
            target_distance = math.hypot(
                target_x - self.cat_root.x,
                target_z - self.cat_root.z,
            )
            if target_distance > 0.5:
                self.walk_target = (target_x, target_z)
                self.walk_state = "WALK"
                return

        raise RuntimeError("Unable to choose a valid cat walking target")

    def update_walking(self, delta_time):
        dt = min(max(delta_time, 0), 0.1)
        self.walk_clock += dt

        if self.walk_state == "IDLE":
            self.walk_state_timer -= dt
            if self.walk_state_timer <= 0:
                self.choose_walk_target()
        elif self.walk_state == "WALK":
            if self.walk_target is None:
                raise RuntimeError("WALK state requires a target")
            delta_x = self.walk_target[0] - self.cat_root.x
            delta_z = self.walk_target[1] - self.cat_root.z
            distance = math.hypot(delta_x, delta_z)
            if distance <= 0.15:
                self.walk_state = "IDLE"
                self.walk_target = None
                self.walk_state_timer = random.uniform(1.5, 3.5)
            else:
                target_rotation = math.degrees(
                    math.atan2(-delta_x, -delta_z),
                )
                rotation_delta = (
                    (target_rotation - self.cat_root.rotation_y + 180) % 360
                    - 180
                )
                turn_amount = 1 - math.exp(-self.walk_turn_response * dt)
                self.cat_root.rotation_y = (
                    self.cat_root.rotation_y + rotation_delta * turn_amount
                ) % 360
                movement_alignment = max(
                    0.15,
                    math.cos(math.radians(rotation_delta)),
                )
                step = min(
                    self.walk_speed * dt * movement_alignment,
                    distance,
                )
                x_min, x_max, z_min, z_max = self.walk_bounds
                self.cat_root.x = min(
                    max(self.cat_root.x + delta_x / distance * step, x_min),
                    x_max,
                )
                self.cat_root.z = min(
                    max(self.cat_root.z + delta_z / distance * step, z_min),
                    z_max,
                )
                self.walk_phase += dt * 8
        else:
            raise ValueError("Unknown walking state: {}".format(self.walk_state))

        target_blend = 1 if self.walk_state == "WALK" else 0
        self.walk_blend += (
            target_blend - self.walk_blend
        ) * min(dt * 6, 1)
        for leg, phase_offset in self.legs:
            leg.rotation_x = (
                math.sin(self.walk_phase + phase_offset)
                * 24
                * self.walk_blend
            )
        self.cat_root.y = (
            self.cat_floor_y
            + abs(math.sin(self.walk_phase * 2)) * 0.025 * self.walk_blend
        )
        self.head.rotation_x = self.head_base_pitch + (
            math.sin(self.walk_phase * 2) * 2 * self.walk_blend
        )
        self.head.rotation_y = (
            math.sin(self.walk_clock * 0.7) * 3 * (1 - self.walk_blend)
        )
        if self.tail_root is not None:
            tail_sway = 4 + 8 * self.walk_blend
            self.tail_root.rotation_z = (
                math.sin(self.walk_clock * 1.7) * tail_sway
            )

    def update(self):
        now = datetime.now()
        minute_key = now.strftime("%Y-%m-%d %H:%M")
        if minute_key != self.last_reminder_check:
            self.last_reminder_check = minute_key
            self.check_scheduled_reminders(now)
        if self.reminder_hide_at is not None and now >= self.reminder_hide_at:
            self.reminder_popup.enabled = False
            self.reminder_hide_at = None
            self.show_next_reminder()

        if self.rotation_drag_active and mouse.left:
            angle = (self.cat_root.rotation_y + mouse.velocity.x * 180) % 360
            self.rotation_slider.value = angle
            self.rotate_cat()

        self.update_walking(time.dt)

        hovered = mouse.hovered_entity == self.head
        if hovered:
            horizontal_motion = mouse.velocity.x
            if abs(horizontal_motion) > 0.0002:
                self.head_rotation_target = -4 if horizontal_motion > 0 else 4
                self.heart_cooldown -= time.dt
                if self.heart_cooldown <= 0:
                    self.spawn_heart()
                    self.heart_cooldown = 0.34
            else:
                self.head_rotation_target = 0
        else:
            self.head_rotation_target = 0
            self.heart_cooldown = 0

        amount = min(time.dt * 5, 1)
        self.head.rotation_z += (
            self.head_rotation_target - self.head.rotation_z
        ) * amount
        self.update_heart_particles()


def main():
    app = Ursina(
        title="고양이 꾸미기 3D",
        size=(1440, 840),
        editor_ui_enabled=False,
        show_ursina_splash=False,
    )
    CatDesigner()
    app.run()


if __name__ == "__main__":
    main()
