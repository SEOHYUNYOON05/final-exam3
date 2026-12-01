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


class CatDesigner(Entity):
    def __init__(self):
        super().__init__(name="cat_designer_controller")

        self.colors = {
            "fur": "#747474",
            "eye": "#C9E68D",
            "pupil": "#050505",
            "nose": "#E798D7",
            "inner_ear": "#F5A4A1",
        }
        self.color_parts = {name: [] for name in self.colors}
        self.pattern_parts = []
        self.color_swatches = {}
        self.pupils = []
        self.heart_particles = []
        self.heart_cooldown = 0
        self.head_rotation_target = 0
        self.rotation_drag_active = False

        self.cat_zoom = 1.0
        self.cat_zoom_min = 0.5
        self.cat_zoom_max = 2.0
        self.cat_base_scale = 2.3
        self.pupil_shapes = ["원본", "세로", "둥근", "작은 점"]
        self.patterns = ["단색", "줄무늬", "점무늬", "삼색"]
        self.pupil_shape = "원본"
        self.pattern = "단색"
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

        AmbientLight(color=color.rgba(0.78, 0.78, 0.78, 1))
        DirectionalLight(
            shadows=False,
            color=color.rgba(0.72, 0.72, 0.72, 1),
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
        model_path = Path(__file__).with_name("assets") / "cat_reference.glb"
        reference_parts = load_reference_cat_meshes(model_path)
        self.cat_root = Entity(
            position=(1.15, 0.08, 0.25),
            scale=self.cat_base_scale * self.cat_zoom,
        )

        body_mesh, body_center = reference_parts["default"]
        body_vertices = np.asarray(body_mesh.vertices) + np.asarray(body_center)
        triangle_indices = np.asarray(body_mesh.triangles, dtype=np.int32)
        triangle_vertices = body_vertices[triangle_indices]
        self.body_surface_triangles = triangle_vertices
        self.add_cat_part(body_mesh, body_center, (1, 1, 1), "fur")

        iris_mesh, iris_center = reference_parts["eye_green"]
        pupil_mesh, pupil_center = reference_parts["eye_black"]
        nose_mesh, nose_center = reference_parts["nose"]
        self.head = Entity(
            parent=self.cat_root,
            position=iris_center,
        )
        self.head.collider = SphereCollider(self.head, radius=0.13)
        self.add_cat_part(
            iris_mesh,
            iris_center,
            (1, 1, 1),
            color_key="eye",
        )
        self.pupils.append(
            self.add_cat_part(
                pupil_mesh,
                pupil_center,
                (1, 1, 1),
                color_key="pupil",
            )
        )
        self.add_cat_part(
            nose_mesh,
            nose_center,
            (1, 1, 1),
            color_key="nose",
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
            text="회전: 0° (좌우 드래그)",
            position=(0.19, -0.34, -0.04),
            scale=0.62,
            color=color.hex("#4B4547"),
        )
        self.zoom_text = Text(
            parent=self.editor_ui,
            text="확대: 100% (두 손가락 스크롤)",
            position=(0.19, -0.28, -0.04),
            scale=0.52,
            color=color.hex("#4B4547"),
        )
        self.rotation_slider = Slider(
            parent=self.editor_ui,
            min=0,
            max=360,
            default=0,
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
        if key == "scroll up":
            self.zoom_cat(1.1)
        elif key == "scroll down":
            self.zoom_cat(1 / 1.1)
        elif key == "left mouse down":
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

    def zoom_cat(self, factor):
        self.cat_zoom = min(
            max(self.cat_zoom * factor, self.cat_zoom_min),
            self.cat_zoom_max,
        )
        self.cat_root.scale = self.cat_base_scale * self.cat_zoom
        self.zoom_text.text = "확대: {}% (두 손가락 스크롤)".format(
            round(self.cat_zoom * 100),
        )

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
        selected_color = colorchooser.askcolor(
            color=self.colors[key],
            title="{} 색 선택".format(
                {"fur": "털", "eye": "눈", "pupil": "동공", "nose": "코"}[key],
            ),
        )[1]
        if selected_color is None:
            return

        self.colors[key] = selected_color.upper()
        self.update_color_parts()
        self.status_text.text = "{} 색상을 적용했습니다.".format(
            {"fur": "털", "eye": "눈", "pupil": "동공", "nose": "코"}[key],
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
            pupil.scale = (width_factor, height_factor, 1)

    def cycle_pattern(self):
        index = (self.patterns.index(self.pattern) + 1) % len(self.patterns)
        self.pattern = self.patterns[index]
        self.apply_pattern()
        self.update_style_controls()

    def apply_pattern(self):
        for part in self.pattern_parts:
            destroy(part)
        self.pattern_parts.clear()

        def add_mark(x, y, width, height, color_hex):
            for side in (-1, 1):
                surface_depths = []
                for angle in np.linspace(0, 2 * math.pi, 17)[:-1]:
                    sample_x = x + width * 0.44 * math.cos(angle)
                    sample_y = y + height * 0.44 * math.sin(angle)
                    depths = self.get_body_surface_depths(sample_x, sample_y)
                    surface_depths.extend(side * depth for depth in depths)

                center_depths = self.get_body_surface_depths(x, y)
                surface_depths.extend(side * depth for depth in center_depths)
                if not surface_depths:
                    raise ValueError(
                        "Pattern mark is outside the reference cat body",
                    )

                z = side * (max(surface_depths) + 0.001)
                self.pattern_parts.append(
                    self.add_cat_part(
                        create_flat_ellipse_mesh(reverse=side < 0),
                        (x, y, z),
                        (width, height, 1),
                        color_hex=color_hex,
                        parent=self.cat_root,
                        shader=unlit_shader,
                    )
                )

        if self.pattern == "줄무늬":
            for x in (-0.22, -0.08, 0.06):
                add_mark(x, 0.53, 0.06, 0.16, "#8A7568")
        elif self.pattern == "점무늬":
            for x, y in (
                (-0.22, 0.52), (-0.12, 0.58), (0, 0.52),
                (0.12, 0.56), (-0.18, 0.46), (0.04, 0.46),
            ):
                add_mark(x, y, 0.06, 0.06, "#9B8374")
        elif self.pattern == "삼색":
            add_mark(-0.18, 0.54, 0.15, 0.13, "#514A46")
            add_mark(0.12, 0.5, 0.13, 0.11, "#F0E0BD")

    def get_body_surface_depths(self, x, y):
        triangles = self.body_surface_triangles
        point_a = triangles[:, 0, :2]
        point_b = triangles[:, 1, :2]
        point_c = triangles[:, 2, :2]
        denominator = (
            (point_b[:, 1] - point_c[:, 1])
            * (point_a[:, 0] - point_c[:, 0])
            + (point_c[:, 0] - point_b[:, 0])
            * (point_a[:, 1] - point_c[:, 1])
        )
        valid = np.abs(denominator) > 1e-12
        denominator = np.where(valid, denominator, 1)
        weight_b = (
            (point_b[:, 1] - point_c[:, 1]) * (x - point_c[:, 0])
            + (point_c[:, 0] - point_b[:, 0]) * (y - point_c[:, 1])
        ) / denominator
        weight_c = (
            (point_c[:, 1] - point_a[:, 1]) * (x - point_c[:, 0])
            + (point_a[:, 0] - point_c[:, 0]) * (y - point_c[:, 1])
        ) / denominator
        weight_a = 1 - weight_b - weight_c
        inside = (
            valid
            & (weight_a >= -1e-6)
            & (weight_b >= -1e-6)
            & (weight_c >= -1e-6)
        )
        if not np.any(inside):
            return ()

        weights = np.column_stack(
            (weight_a[inside], weight_b[inside], weight_c[inside]),
        )
        return tuple(
            np.sum(triangles[inside, :, 2] * weights, axis=1)
        )

    def update_style_controls(self):
        self.pupil_button.text = "동공 모양: {}".format(self.pupil_shape)
        self.pattern_button.text = "무늬: {}".format(self.pattern)

    def randomize(self):
        self.colors["fur"] = random.choice(
            ["#FFFDF8", "#F3C47F", "#A9A29A", "#D8A47F",
             "#D9BFA5", "#7C6C63", "#E8DFC6", "#B55F55"],
        )
        self.colors["eye"] = random.choice(
            ["#79A85B", "#59A0C5", "#D3A43A", "#87A96B",
             "#8C79A8", "#70C1A2", "#3A211C"],
        )
        self.colors["pupil"] = random.choice(
            ["#171717", "#263238", "#101010"],
        )
        self.colors["nose"] = random.choice(
            ["#C86A75", "#A67872", "#D39AA5", "#3A211C"],
        )
        self.colors["inner_ear"] = random.choice(
            ["#F5A4A1", "#E6A2A8", "#C98D86", "#F1BDC1"],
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
