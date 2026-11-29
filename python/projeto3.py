from __future__ import annotations

import math
import random
import time
from typing import Any

import graphics_math as gm
import wgpu
from rendercanvas.glfw import RenderCanvas, loop

from camera3d import Camera3D
from pointlight import PointLight
from shader import Shader
from pipeline import Pipeline
from phongmaterial import PhongMaterial
from transform import Transform
from node import Node
from scene import Scene
from renderer import Renderer
from engine import Engine
from shape import Shape
from cube import Cube
from sphere import Sphere
import numpy as np


class FloorTop(Shape):
    """Plano unitário horizontal em y = 0 (x,z em [-0.5, 0.5]) com normal +Y.
    Usado para marcar o stencil apenas na face superior refletora do chão."""

    def __init__(self, device: wgpu.GPUDevice) -> None:
        coords = np.array([
            -0.5, 0.0, -0.5,
            -0.5, 0.0,  0.5,
             0.5, 0.0,  0.5,
             0.5, 0.0, -0.5,
        ], dtype="float32")
        normals = np.array([
            0.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
        ], dtype="float32")
        indices = np.array([0, 1, 2, 0, 2, 3], dtype="uint32")

        self.coord_vbo = device.create_buffer_with_data(data=coords, usage=wgpu.BufferUsage.VERTEX)
        self.normal_vbo = device.create_buffer_with_data(data=normals, usage=wgpu.BufferUsage.VERTEX)
        self.ibo = device.create_buffer_with_data(data=indices, usage=wgpu.BufferUsage.INDEX)

    def draw(self, st: Any) -> None:
        first_instance = st.get_shader().commit_matrix(st)
        st.render_pass.set_vertex_buffer(0, self.coord_vbo)
        st.render_pass.set_vertex_buffer(1, self.normal_vbo)
        st.render_pass.set_index_buffer(self.ibo, wgpu.IndexFormat.uint32)
        st.render_pass.draw_indexed(6, 1, 0, 0, first_instance)


class MSAARenderer(Renderer):
    """Renderer estendido com suporte a Multisample Anti-Aliasing (MSAA)
    e Stencil Buffer (depth24plus-stencil8) para reflexões e sombras planares."""

    def __init__(
        self,
        device: wgpu.GPUDevice,
        sample_count: int = 4,
        clear_value: tuple[float, float, float, float] = (0.10, 0.11, 0.14, 1.0),
    ) -> None:
        super().__init__(device, depth_test=True, clear_value=clear_value, depth_format="depth24plus-stencil8")
        self.sample_count = sample_count
        self._msaa_texture: wgpu.GPUTexture | None = None
        self._msaa_view: wgpu.GPUTextureView | None = None
        self._current_size: tuple[int, int] = (0, 0)
        self._current_samples: int = 0

    def _ensure_attachments(self, size: tuple[int, int], target_format: str) -> None:
        if (
            self._depth_texture is not None
            and self._current_size == size
            and self._current_samples == self.sample_count
        ):
            return

        self._current_size = size
        self._current_samples = self.sample_count

        if self._depth_texture is not None:
            self._depth_texture.destroy()
        self._depth_texture = self.device.create_texture(
            size=(size[0], size[1], 1),
            format="depth24plus-stencil8",
            sample_count=self.sample_count,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        self._depth_view = self._depth_texture.create_view()

        if self._msaa_texture is not None:
            self._msaa_texture.destroy()
            self._msaa_texture = None
            self._msaa_view = None

        if self.sample_count > 1:
            self._msaa_texture = self.device.create_texture(
                size=(size[0], size[1], 1),
                format=target_format,
                sample_count=self.sample_count,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self._msaa_view = self._msaa_texture.create_view()

    def render(self, target_texture: wgpu.GPUTexture, scene: Scene, camera: Camera3D) -> None:
        size = (target_texture.width, target_texture.height)
        if size[0] <= 0 or size[1] <= 0:
            return
        self._ensure_attachments(size, target_texture.format)

        encoder = self.device.create_command_encoder()

        depth_stencil_attachment = {
            "view": self._depth_view,
            "depth_clear_value": 1.0,
            "depth_load_op": "clear",
            "depth_store_op": "store",
            "stencil_clear_value": 0,
            "stencil_load_op": "clear",
            "stencil_store_op": "store",
        }

        if self.sample_count > 1:
            color_attachment = {
                "view": self._msaa_view,
                "resolve_target": target_texture.create_view(),
                "clear_value": self.clear_value,
                "load_op": "clear",
                "store_op": "discard",
            }
        else:
            color_attachment = {
                "view": target_texture.create_view(),
                "clear_value": self.clear_value,
                "load_op": "clear",
                "store_op": "store",
            }

        render_pass = encoder.begin_render_pass(
            color_attachments=[color_attachment],
            depth_stencil_attachment=depth_stencil_attachment,
        )

        from state import State
        st = State(camera, self.device, render_pass, size)
        scene.render(st)
        for shd in st.get_matrix_shaders():
            shd.flush_matrices()

        render_pass.end()
        self.device.queue.submit([encoder.finish()])


class Ball:
    def __init__(self, x: float, y: float, z: float, radius: float, transform: Transform) -> None:
        self.pos = [x, y, z]
        self.vel = [random.uniform(-1.8, 1.8), random.uniform(-0.5, 1.5), random.uniform(-1.8, 1.8)]
        self.radius = radius
        self.mass = radius ** 3
        self.transform = transform
        self.sync_transform()

    def sync_transform(self) -> None:
        self.transform.load_identity()
        self.transform.translate(self.pos[0], self.pos[1], self.pos[2])
        self.transform.scale(self.radius, self.radius, self.radius)


class BallPoolEngine(Engine):
    """Simulação física em CPU para a piscina de bolas (gravidade, quique e colisões esfera-esfera com massa)."""

    def __init__(self, balls: list[Ball], half_size: float = 2.15) -> None:
        self.balls = balls
        self.half_size = half_size
        self.gravity = -9.8
        self.restitution = 0.82
        self.paused = False

    def reset_balls(self) -> None:
        for i, b in enumerate(self.balls):
            row = i // 6
            col = i % 6
            b.pos = [
                -1.45 + col * 0.56 + random.uniform(-0.08, 0.08),
                1.1 + row * 0.58 + random.uniform(0.0, 0.5),
                -1.45 + (i % 5) * 0.68 + random.uniform(-0.08, 0.08),
            ]
            b.vel = [random.uniform(-2.0, 2.0), random.uniform(-0.5, 1.0), random.uniform(-2.0, 2.0)]
            b.sync_transform()

    def shake_balls(self) -> None:
        """Aplica um impulso para cima e lateral nas bolas (ótimo para demonstrar a física no vídeo)."""
        for b in self.balls:
            b.vel[0] += random.uniform(-3.0, 3.0)
            b.vel[1] += random.uniform(3.5, 6.2)
            b.vel[2] += random.uniform(-3.0, 3.0)

    def update(self, dt: float) -> None:
        if self.paused:
            return
        dt = min(dt, 0.033)
        substeps = 3
        sub_dt = dt / substeps

        for _ in range(substeps):
            for b in self.balls:
                b.vel[1] += self.gravity * sub_dt
                b.pos[0] += b.vel[0] * sub_dt
                b.pos[1] += b.vel[1] * sub_dt
                b.pos[2] += b.vel[2] * sub_dt

                # Chão (y = 0)
                if b.pos[1] - b.radius < 0.0:
                    b.pos[1] = b.radius
                    b.vel[1] = -b.vel[1] * self.restitution
                    b.vel[0] *= 0.995
                    b.vel[2] *= 0.995

                # Paredes laterais em X e Z
                limit = self.half_size - b.radius
                if b.pos[0] < -limit:
                    b.pos[0] = -limit
                    b.vel[0] = -b.vel[0] * self.restitution
                elif b.pos[0] > limit:
                    b.pos[0] = limit
                    b.vel[0] = -b.vel[0] * self.restitution

                if b.pos[2] < -limit:
                    b.pos[2] = -limit
                    b.vel[2] = -b.vel[2] * self.restitution
                elif b.pos[2] > limit:
                    b.pos[2] = limit
                    b.vel[2] = -b.vel[2] * self.restitution

            # Colisão elástica esfera-esfera O(n^2)
            n = len(self.balls)
            for i in range(n):
                bi = self.balls[i]
                for j in range(i + 1, n):
                    bj = self.balls[j]
                    dx = bj.pos[0] - bi.pos[0]
                    dy = bj.pos[1] - bi.pos[1]
                    dz = bj.pos[2] - bi.pos[2]
                    dist_sq = dx * dx + dy * dy + dz * dz
                    min_dist = bi.radius + bj.radius

                    if 0.00001 < dist_sq < min_dist * min_dist:
                        dist = math.sqrt(dist_sq)
                        nx, ny, nz = dx / dist, dy / dist, dz / dist

                        overlap = 0.5 * (min_dist - dist)
                        bi.pos[0] -= nx * overlap
                        bi.pos[1] -= ny * overlap
                        bi.pos[2] -= nz * overlap
                        bj.pos[0] += nx * overlap
                        bj.pos[1] += ny * overlap
                        bj.pos[2] += nz * overlap

                        rvx = bj.vel[0] - bi.vel[0]
                        rvy = bj.vel[1] - bi.vel[1]
                        rvz = bj.vel[2] - bi.vel[2]
                        vel_along_normal = rvx * nx + rvy * ny + rvz * nz

                        if vel_along_normal < 0:
                            inv_mi = 1.0 / bi.mass
                            inv_mj = 1.0 / bj.mass
                            imp = -(1.0 + self.restitution) * vel_along_normal / (inv_mi + inv_mj)
                            bi.vel[0] -= imp * inv_mi * nx
                            bi.vel[1] -= imp * inv_mi * ny
                            bi.vel[2] -= imp * inv_mi * nz
                            bj.vel[0] += imp * inv_mj * nx
                            bj.vel[1] += imp * inv_mj * ny
                            bj.vel[2] += imp * inv_mj * nz

            # Re-clamp pós-colisão para evitar que bolas empilhadas afundem no chão ou atravessem paredes
            for b in self.balls:
                if b.pos[1] < b.radius:
                    b.pos[1] = b.radius
                limit = self.half_size - b.radius
                if b.pos[0] < -limit:
                    b.pos[0] = -limit
                elif b.pos[0] > limit:
                    b.pos[0] = limit
                if b.pos[2] < -limit:
                    b.pos[2] = -limit
                elif b.pos[2] > limit:
                    b.pos[2] = limit

        for b in self.balls:
            b.sync_transform()


def build_planar_shadow_matrix(light_pos: tuple[float, float, float], plane_y: float = 0.003) -> np.ndarray:
    """Matriz de projeção planar da luz pontual sobre o plano horizontal y = plane_y."""
    lx, ly, lz = light_pos
    # Plano horizontal y = plane_y -> 0*x + 1*y + 0*z - plane_y = 0
    d_plane = -plane_y
    dot = ly + d_plane  # B*ly + D

    return np.array([
        [dot,  -lx,       0.0, -lx * d_plane],
        [0.0,   dot - ly, 0.0, -ly * d_plane],
        [0.0,  -lz,       dot, -lz * d_plane],
        [0.0,  -1.0,      0.0,  dot - d_plane],
    ], dtype=np.float32)


# Variáveis globais da aplicação
canvas: RenderCanvas
device: wgpu.GPUDevice
context: Any
target_format: str
renderer: MSAARenderer
camera: Camera3D
scene: Scene
pool_engine: BallPoolEngine | None = None

msaa_enabled: bool = True
show_reflection: bool = True
show_shadows: bool = True
light_enabled: bool = True
node_reflection_root: Node
node_shadow_root: Node

viewer_pos: gm.Vec3 = gm.vec3(6.4, 4.3, 7.8)
light_pos: tuple[float, float, float] = (0.0, 4.6, 0.0)

last_time: float = 0.0
frame_count: int = 0
fps_timer: float = 0.0


def build_scene(sample_count: int) -> Scene:
    global pool_engine, node_reflection_root, node_shadow_root

    def make_light(pos: tuple[float, float, float]) -> PointLight:
        lt = PointLight(pos[0], pos[1], pos[2], space="world")
        if light_enabled:
            lt.set_ambient(0.22, 0.22, 0.25)
            lt.set_diffuse(0.85, 0.85, 0.85)
            lt.set_specular(1.0, 1.0, 1.0)
        else:
            # Luz apagada: apenas penumbra ambiente bem fraca, sem difusa nem especular
            lt.set_ambient(0.06, 0.07, 0.10)
            lt.set_diffuse(0.0, 0.0, 0.0)
            lt.set_specular(0.0, 0.0, 0.0)
        return lt

    # Shaders: Normal (clip_y = 0), Reflexo (luz espelhada em Y e clip_y = 1) e Sombra Planar
    light_normal = make_light(light_pos)
    light_reflect = make_light((light_pos[0], -light_pos[1], light_pos[2]))
    light_shadow = make_light(light_pos)

    shd_normal = Shader(device, "../shaders/ilum_frag/proj3.wgsl", light=light_normal, space="world")
    shd_normal.set_value("clip_y", gm.vec4(0.0, 0.0, 0.0, 0.0))

    shd_reflect = Shader(device, "../shaders/ilum_frag/proj3.wgsl", light=light_reflect, space="world")
    shd_reflect.set_value("clip_y", gm.vec4(1.0, 0.0, 0.0, 0.0))

    shd_shadow = Shader(device, "../shaders/ilum_frag/proj3_shadow.wgsl", light=light_shadow, space="world")
    shd_shadow.set_value("shadow_matrix", build_planar_shadow_matrix(light_pos, plane_y=0.003))

    vbo_3d = [
        {"array_stride": 3 * 4, "step_mode": "vertex", "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}]},
        {"array_stride": 3 * 4, "step_mode": "vertex", "attributes": [{"format": "float32x3", "offset": 0, "var_name": "normal"}]},
    ]
    for shd in (shd_normal, shd_reflect, shd_shadow):
        shd.set_vertex_buffers(vbo_3d)

    # Materiais do cenário temático (Brinquedoteca Moderna + Teto com Luminária)
    mat_floor = PhongMaterial(0.14, 0.18, 0.25, opacity=0.64)   # Piso escuro polido semitransparente
    mat_floor.set_shininess(64.0)
    mat_border = PhongMaterial(0.78, 0.80, 0.85, opacity=1.0)   # Moldura clara do piso
    mat_wall = PhongMaterial(0.20, 0.48, 0.68, opacity=1.0)     # Paredes da piscina de bolas (azul petróleo)
    mat_wall_trim = PhongMaterial(0.95, 0.72, 0.20, opacity=1.0)  # Borda superior acolchoada (amarelo)
    mat_post = PhongMaterial(0.90, 0.90, 0.94, opacity=1.0)     # Postes e arco da piscina
    mat_arch_top = PhongMaterial(0.92, 0.30, 0.32, opacity=1.0) # Travessa superior do arco (vermelho)
    mat_slide = PhongMaterial(0.95, 0.50, 0.18, opacity=1.0)    # Escorregador laranja
    mat_slide_base = PhongMaterial(0.32, 0.62, 0.45, opacity=1.0)  # Escada/base verde do escorregador
    mat_ceiling = PhongMaterial(0.32, 0.35, 0.42, opacity=1.0)  # Pilares e vigas do teto
    mat_lamp_shade = PhongMaterial(0.18, 0.20, 0.24, opacity=1.0)  # Cúpula escura da luminária
    mat_lamp_shade.set_shininess(48.0)
    if light_enabled:
        mat_lamp_bulb = PhongMaterial(4.2, 3.7, 2.2, opacity=1.0)   # Bulbo aceso (brilho quente)
    else:
        mat_lamp_bulb = PhongMaterial(0.45, 0.45, 0.50, opacity=1.0)  # Bulbo apagado (vidro frio)

    ball_palette = [
        PhongMaterial(0.95, 0.24, 0.26),  # Vermelho
        PhongMaterial(0.22, 0.82, 0.38),  # Verde
        PhongMaterial(0.22, 0.56, 0.96),  # Azul
        PhongMaterial(0.98, 0.82, 0.18),  # Amarelo
        PhongMaterial(0.86, 0.30, 0.84),  # Magenta
        PhongMaterial(0.18, 0.84, 0.86),  # Ciano
    ]
    for m in ball_palette:
        m.set_shininess(72.0)

    all_materials = [
        mat_floor, mat_border, mat_wall, mat_wall_trim, mat_post, mat_arch_top,
        mat_slide, mat_slide_base, mat_ceiling, mat_lamp_shade, mat_lamp_bulb,
        *ball_palette,
    ]
    for shd in (shd_normal, shd_reflect, shd_shadow):
        for m in all_materials:
            shd.add_material(m)

    msaa_cfg = {"count": sample_count}
    blend_alpha = {
        "color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
        "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
    }

    # 1. Pipeline para marcar o Stencil do chão
    pip_stencil_floor = Pipeline(
        shd_normal,
        target_format,
        primitive={"cull_mode": "back"},
        multisample=msaa_cfg,
        write_mask=0,
        stencil_reference=1,
        depth_stencil={
            "format": "depth24plus-stencil8",
            "depth_write_enabled": False,
            "depth_compare": wgpu.CompareFunction.less,
            "stencil_front": {"compare": "always", "fail_op": "keep", "depth_fail_op": "keep", "pass_op": "replace"},
            "stencil_back": {"compare": "never", "fail_op": "keep", "depth_fail_op": "keep", "pass_op": "keep"},
        },
    )

    # 2. Pipeline da Reflexão Planar
    pip_reflection = Pipeline(
        shd_reflect,
        target_format,
        primitive={"cull_mode": "back", "front_face": "cw"},
        multisample=msaa_cfg,
        stencil_reference=1,
        depth_stencil={
            "format": "depth24plus-stencil8",
            "depth_write_enabled": True,
            "depth_compare": wgpu.CompareFunction.less,
            "stencil_front": {"compare": "equal", "fail_op": "keep", "depth_fail_op": "keep", "pass_op": "keep"},
            "stencil_back": {"compare": "equal", "fail_op": "keep", "depth_fail_op": "keep", "pass_op": "keep"},
        },
    )

    # 3. Pipeline do Chão Semitransparente
    pip_floor_blend = Pipeline(
        shd_normal,
        target_format,
        primitive={"cull_mode": "back"},
        multisample=msaa_cfg,
        blend=blend_alpha,
        depth_stencil={
            "format": "depth24plus-stencil8",
            "depth_write_enabled": True,
            "depth_compare": wgpu.CompareFunction.less,
        },
    )

    # 4. Pipeline das Sombras Planares
    pip_shadow = Pipeline(
        shd_shadow,
        target_format,
        multisample=msaa_cfg,
        blend=blend_alpha,
        stencil_reference=1,
        depth_stencil={
            "format": "depth24plus-stencil8",
            "depth_write_enabled": False,
            "depth_compare": wgpu.CompareFunction.less_equal,
            "stencil_front": {"compare": "equal", "fail_op": "keep", "depth_fail_op": "keep", "pass_op": "increment-clamp"},
            "stencil_back": {"compare": "equal", "fail_op": "keep", "depth_fail_op": "keep", "pass_op": "increment-clamp"},
        },
    )

    # 5. Pipeline Principal da Cena Real
    pip_scene = Pipeline(
        shd_normal,
        target_format,
        primitive={"cull_mode": "back", "front_face": "ccw"},
        multisample=msaa_cfg,
        depth_stencil={
            "format": "depth24plus-stencil8",
            "depth_write_enabled": True,
            "depth_compare": wgpu.CompareFunction.less,
        },
    )

    cube = Cube(device)
    sphere = Sphere(device)
    floor_top = FloorTop(device)

    # Geometria do Chão
    floor_size = 7.8
    trf_floor_stencil = Transform()
    trf_floor_stencil.scale(floor_size, 1.0, floor_size)
    trf_floor = Transform()
    trf_floor.translate(0.0, -0.12, 0.0)
    trf_floor.scale(floor_size, 0.12, floor_size)
    node_floor_stencil = Node(pip_stencil_floor, trf_floor_stencil, [mat_floor], [floor_top])
    node_floor_visible = Node(pip_floor_blend, trf_floor, [mat_floor], [cube])

    # Prepara os objetos Transform das 30 bolas com raios variados (partilhados entre cena, reflexo e sombra)
    ball_transforms: list[Transform] = []
    balls: list[Ball] = []
    rng_init = random.Random(42)
    for i in range(30):
        trf_b = Transform()
        radius = rng_init.uniform(0.19, 0.27)
        b = Ball(0.0, 1.0, 0.0, radius=radius, transform=trf_b)
        balls.append(b)
        ball_transforms.append(trf_b)

    if pool_engine is None:
        pool_engine = BallPoolEngine(balls, half_size=2.15)
        pool_engine.reset_balls()
    else:
        for old_b, new_b in zip(pool_engine.balls, balls):
            new_b.pos = list(old_b.pos)
            new_b.vel = list(old_b.vel)
            new_b.radius = old_b.radius
            new_b.mass = old_b.mass
            new_b.sync_transform()
        pool_engine.balls = balls

    def add_box(
        dst: list[Node],
        pos: tuple[float, float, float],
        scale: tuple[float, float, float],
        mat: PhongMaterial,
        rot_y: float = 0.0,
        rot_x: float = 0.0,
    ) -> None:
        trf = Transform()
        trf.translate(pos[0], pos[1], pos[2])
        if rot_y != 0.0:
            trf.rotate(rot_y, 0.0, 1.0, 0.0)
        if rot_x != 0.0:
            trf.rotate(rot_x, 1.0, 0.0, 0.0)
        trf.scale(scale[0], scale[1], scale[2])
        dst.append(Node(None, trf, [mat], [cube]))

    def add_ball_decor(
        dst: list[Node],
        pos: tuple[float, float, float],
        radius: float,
        mat: PhongMaterial,
    ) -> None:
        trf = Transform()
        trf.translate(pos[0], pos[1], pos[2])
        trf.scale(radius, radius, radius)
        dst.append(Node(None, trf, [mat], [sphere]))

    def make_playroom_group() -> list[Node]:
        """Objetos da brinquedoteca abaixo da altura da lâmpada (projetam sombra e reflexo)."""
        nodes_list: list[Node] = []

        # 1. Piscina de bolas: paredes azuis + borda superior amarela acolchoada
        wall_positions = [
            (0.0, 0.0, -2.25, 4.7, 0.44, 0.20),
            (0.0, 0.0,  2.25, 4.7, 0.44, 0.20),
            (-2.25, 0.0, 0.0, 0.20, 0.44, 4.3),
            ( 2.25, 0.0, 0.0, 0.20, 0.44, 4.3),
        ]
        for wx, wy, wz, sx, sy, sz in wall_positions:
            add_box(nodes_list, (wx, wy, wz), (sx, sy, sz), mat_wall)
            add_box(nodes_list, (wx, 0.44, wz), (sx + 0.04, 0.07, sz + 0.04), mat_wall_trim)

        # 2. Postes nos 4 cantos da piscina encimados por esferas coloridas
        corners = [
            (-2.25, -2.25, ball_palette[0]),
            ( 2.25, -2.25, ball_palette[3]),
            (-2.25,  2.25, ball_palette[2]),
            ( 2.25,  2.25, ball_palette[1]),
        ]
        for cx, cz, cmat in corners:
            add_box(nodes_list, (cx, 0.0, cz), (0.26, 0.78, 0.26), mat_post)
            add_ball_decor(nodes_list, (cx, 0.90, cz), 0.16, cmat)

        # 3. Arco decorativo ("Ball Pit Arch") na lateral traseira da piscina
        add_box(nodes_list, (-1.35, 0.0, -2.25), (0.16, 2.10, 0.16), mat_post)
        add_box(nodes_list, ( 1.35, 0.0, -2.25), (0.16, 2.10, 0.16), mat_post)
        add_box(nodes_list, ( 0.0, 2.02, -2.25), (2.98, 0.20, 0.22), mat_arch_top)
        add_ball_decor(nodes_list, (-0.85, 2.34, -2.25), 0.13, ball_palette[3])
        add_ball_decor(nodes_list, ( 0.00, 2.38, -2.25), 0.16, ball_palette[5])
        add_ball_decor(nodes_list, ( 0.85, 2.34, -2.25), 0.13, ball_palette[1])

        # 4. Escorregador decorativo ao lado direito da piscina (ótimo para sombra e MSAA nas diagonais)
        add_box(nodes_list, (3.05, 0.0, -0.90), (0.76, 1.00, 0.76), mat_slide_base)  # Plataforma
        add_box(nodes_list, (3.05, 0.0, -1.55), (0.70, 0.66, 0.42), mat_slide_base)  # Degrau 2
        add_box(nodes_list, (3.05, 0.0, -2.02), (0.70, 0.33, 0.42), mat_slide_base)  # Degrau 1
        # Corrimãos laterais da plataforma
        add_box(nodes_list, (2.71, 1.00, -0.90), (0.07, 0.48, 0.76), mat_post)
        add_box(nodes_list, (3.39, 1.00, -0.90), (0.07, 0.48, 0.76), mat_post)
        # Rampa inclinada descendo para +Z
        add_box(nodes_list, (3.05, 0.50, 0.28), (0.66, 0.10, 1.85), mat_slide, rot_x=29.0)
        # Bordas laterais da rampa
        add_box(nodes_list, (2.72, 0.56, 0.28), (0.06, 0.14, 1.85), mat_wall_trim, rot_x=29.0)
        add_box(nodes_list, (3.38, 0.56, 0.28), (0.06, 0.14, 1.85), mat_wall_trim, rot_x=29.0)

        # 5. Torre de blocos de montar coloridos (arestas rotacionadas destacam o MSAA 4x vs 1x)
        add_box(nodes_list, (-3.05, 0.00, 1.80), (0.76, 0.76, 0.76), ball_palette[0], rot_y=18.0)
        add_box(nodes_list, (-3.05, 0.76, 1.80), (0.58, 0.58, 0.58), ball_palette[3], rot_y=-28.0)
        add_box(nodes_list, (-3.05, 1.34, 1.80), (0.42, 0.42, 0.42), ball_palette[5], rot_y=36.0)
        add_box(nodes_list, (-3.00, 0.00, 0.65), (0.48, 0.48, 0.48), ball_palette[4], rot_y=42.0)

        # 6. As 30 bolas físicas da piscina
        for i, trf_b in enumerate(ball_transforms):
            mat_b = ball_palette[i % len(ball_palette)]
            nodes_list.append(Node(None, trf_b, [mat_b], [sphere]))

        return nodes_list

    def make_ceiling_group() -> list[Node]:
        """Estrutura do teto vazado com vigas, colunas nos cantos e luminária pendente em light_pos.
        Fica fora do passe de sombra planar pois possui vértices acima da fonte de luz (y >= ly)."""
        nodes_list: list[Node] = []
        lx, ly, lz = light_pos
        half_room = 3.72
        ceiling_y = 5.50

        # Moldura sutil no contorno do chão (mostra onde o stencil limita sombras e reflexos)
        add_box(nodes_list, (0.0, -0.02, -3.93), (7.96, 0.06, 0.08), mat_border)
        add_box(nodes_list, (0.0, -0.02,  3.93), (7.96, 0.06, 0.08), mat_border)
        add_box(nodes_list, (-3.93, -0.02, 0.0), (0.08, 0.06, 7.80), mat_border)
        add_box(nodes_list, ( 3.93, -0.02, 0.0), (0.08, 0.06, 7.80), mat_border)

        # 4 colunas finas nos cantos sustentando o teto
        for sx in (-half_room, half_room):
            for sz in (-half_room, half_room):
                add_box(nodes_list, (sx, 0.0, sz), (0.20, ceiling_y, 0.20), mat_ceiling)

        # Moldura perimetral do teto
        add_box(nodes_list, (0.0, ceiling_y, -half_room), (2 * half_room + 0.20, 0.22, 0.22), mat_ceiling)
        add_box(nodes_list, (0.0, ceiling_y,  half_room), (2 * half_room + 0.20, 0.22, 0.22), mat_ceiling)
        add_box(nodes_list, (-half_room, ceiling_y, 0.0), (0.22, 0.22, 2 * half_room - 0.20), mat_ceiling)
        add_box(nodes_list, ( half_room, ceiling_y, 0.0), (0.22, 0.22, 2 * half_room - 0.20), mat_ceiling)

        # Vigas transversais simétricas no teto cruzando exatamente acima da luminária central
        add_box(nodes_list, (0.0, ceiling_y + 0.02,  lz), (2 * half_room - 0.20, 0.16, 0.16), mat_ceiling)
        add_box(nodes_list, (lx,  ceiling_y + 0.02, 0.0), (0.16, 0.16, 2 * half_room - 0.20), mat_ceiling)

        # Luminária pendente descendo da viga exatamente até light_pos
        add_box(nodes_list, (lx, ly + 0.26, lz), (0.06, ceiling_y - (ly + 0.24), 0.06), mat_lamp_shade)  # Haste
        add_box(nodes_list, (lx, ly + 0.18, lz), (0.40, 0.14, 0.40), mat_lamp_shade)  # Topo da cúpula
        add_box(nodes_list, (lx, ly + 0.06, lz), (0.68, 0.14, 0.68), mat_lamp_shade)  # Aba da cúpula
        add_ball_decor(nodes_list, (lx, ly, lz), 0.17, mat_lamp_bulb)                 # Lâmpada

        return nodes_list

    # Nó de Reflexão Planar
    trf_reflect = Transform()
    trf_reflect.scale(1.0, -1.0, 1.0)
    node_reflection_root = Node(
        pip_reflection,
        trf_reflect,
        nodes=(make_playroom_group() + make_ceiling_group()) if show_reflection else [],
    )

    # Nó de Sombras Planares
    node_shadow_root = Node(pip_shadow, nodes=make_playroom_group() if (show_shadows and light_enabled) else [])

    # Nó da Cena Real
    node_real_root = Node(pip_scene, nodes=make_playroom_group() + make_ceiling_group())

    root = Node(nodes=[
        node_floor_stencil,
        node_reflection_root,
        node_floor_visible,
        node_shadow_root,
        node_real_root,
    ])
    scn = Scene(root)
    scn.add_engine(pool_engine)
    return scn


def on_key(event: Any) -> None:
    global msaa_enabled, show_reflection, show_shadows, light_enabled, scene, renderer

    key = event["key"]
    if key == "1":
        msaa_enabled = not msaa_enabled
        samples = 4 if msaa_enabled else 1
        renderer.sample_count = samples
        scene = build_scene(samples)
        print(f"[TECLADO] MSAA: {'LIGADO (4x)' if msaa_enabled else 'DESLIGADO (1x - Sem Anti-Aliasing)'}")
    elif key == "2":
        pool_engine.paused = not pool_engine.paused
        print(f"[TECLADO] Simulação Física: {'PAUSADA' if pool_engine.paused else 'ATIVA'}")
    elif key == "3":
        pool_engine.reset_balls()
        print("[TECLADO] Piscina de bolas reiniciada!")
    elif key == "4":
        show_reflection = not show_reflection
        scene = build_scene(4 if msaa_enabled else 1)
        print(f"[TECLADO] Reflexão Planar (Stencil): {'LIGADA' if show_reflection else 'DESLIGADA'}")
    elif key == "5":
        show_shadows = not show_shadows
        scene = build_scene(4 if msaa_enabled else 1)
        print(f"[TECLADO] Sombras Planares (Stencil): {'LIGADAS' if show_shadows else 'DESLIGADAS'}")
    elif key == "6":
        light_enabled = not light_enabled
        scene = build_scene(4 if msaa_enabled else 1)
        print(f"[TECLADO] Luz da Lâmpada: {'LIGADA' if light_enabled else 'DESLIGADA'}")
    elif key == " ":
        if pool_engine is not None:
            pool_engine.shake_balls()
            print("[TECLADO] Impulso aplicado na piscina de bolas!")
    elif key == "q":
        canvas.close()


def draw() -> None:
    global last_time, frame_count, fps_timer

    now = time.perf_counter()
    dt = now - last_time if last_time > 0.0 else 0.016
    last_time = now

    frame_count += 1
    fps_timer += dt
    if fps_timer >= 1.5:
        fps = frame_count / fps_timer
        if hasattr(canvas, "set_title"):
            canvas.set_title(
                f"Projeto 3 | MSAA: {'4x' if msaa_enabled else '1x'} | Luz: {'ON' if light_enabled else 'OFF'} | FPS: {fps:.1f}"
            )
        frame_count = 0
        fps_timer = 0.0

    scene.update(dt)
    target_texture = context.get_current_texture()
    renderer.render(target_texture, scene, camera)


def main() -> None:
    global canvas, device, context, target_format, renderer, camera, scene

    canvas = RenderCanvas(
        size=(960, 680),
        title="Projeto 3: Piscina de Bolas, MSAA, Reflexão e Sombra Planar",
        update_mode="continuous",
        max_fps=60,
    )
    adapter = wgpu.gpu.request_adapter_sync()
    device = adapter.request_device_sync()
    context = canvas.get_context("wgpu")

    target_format = context.get_preferred_format(device.adapter)
    context.configure(device=device, format=target_format)

    camera = Camera3D(viewer_pos[0], viewer_pos[1], viewer_pos[2])
    camera.set_center(0.0, 1.1, 0.0)
    arcball = camera.create_arcball()
    arcball.attach(canvas)

    renderer = MSAARenderer(device, sample_count=4, clear_value=(0.10, 0.11, 0.14, 1.0))
    scene = build_scene(sample_count=4)

    canvas.add_event_handler(on_key, "key_down")
    canvas.request_draw(draw)

    print("\n================ CONTROLES DO PROJETO 3 ================")
    print(" [1] Alternar MSAA (4x Anti-Aliasing vs 1x Sem Filtro)")
    print(" [2] Pausar / Retomar Física da Piscina de Bolas")
    print(" [3] Reiniciar Bolas no Ar")
    print(" [4] Ligar / Desligar Reflexão Planar (Stencil Buffer)")
    print(" [5] Ligar / Desligar Sombras Planares (Stencil Buffer)")
    print(" [6] Ligar / Desligar Luz da Lâmpada")
    print(" [Espaço] Sacudir / Dar impulso nas bolas")
    print(" [Arcball] Clique e arraste para orbitar a cena")
    print(" [Q] Fechar aplicação")
    print("========================================================\n")
    loop.run()


if __name__ == "__main__":
    main()