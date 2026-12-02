from itertools import product

import mujoco
import numpy as np
from PIL import Image

from .engine import scene


EDGES = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
         (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))


def save_frames(layout, result, path):
    """Сохраняет последний кадр с рёбрами коробок с двух углов паллеты."""
    layout = dict(layout, boxes=result['boxes'], sheets=result['sheets'])
    count = len(layout['boxes'])
    model, data, _ = scene(layout, count, count, 1 / 240)
    model.vis.global_.offwidth = 1200
    model.vis.global_.offheight = 1000
    model.vis.headlight.ambient[:] = [.7, .7, .7]
    model.vis.headlight.diffuse[:] = [.7, .7, .7]
    corners = []
    signs = np.array(list(product((-1, 1), repeat=3)))
    for index in range(count):
        escaped = layout['boxes'][index]['id'] in result['escaped_box_ids']
        geom = model.geom(f'fixed_{index}')
        geom.rgba = [.9, .3, .15, 1] if escaped else [.4, .65, .8, 1]
        rotation = data.geom_xmat[geom.id].reshape(3, 3)
        corners.append((signs * (geom.size + .0007)) @ rotation.T + data.geom_xpos[geom.id])
    model.geom('pallet').rgba = [.65, .5, .3, 1]
    model.geom('wall').rgba = [.4, .45, .5, 1]

    vertices = np.concatenate(corners)
    lower = np.minimum(vertices.min(axis=0), [0, 0, -.05])
    upper = np.maximum(vertices.max(axis=0),
                       [layout['pallet']['length'] / 1000, layout['pallet']['width'] / 1000, 1])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (lower + upper) / 2
    camera.distance = np.linalg.norm(upper - lower) * 1.5
    camera.elevation = -30

    with mujoco.Renderer(model, height=1000, width=1200) as renderer:
        for side, angle in [('left', 135), ('right', 225)]:
            camera.azimuth = angle
            renderer.update_scene(data, camera=camera)
            view = renderer.scene
            for points in corners:
                for a, b in EDGES:
                    line = view.geoms[view.ngeom]
                    mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                                       np.eye(3).ravel(), [.1, .12, .15, 1])
                    mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 2, points[a], points[b])
                    view.ngeom += 1
            Image.fromarray(renderer.render()).save(path.with_name(f'{path.stem}_{side}.png'))
