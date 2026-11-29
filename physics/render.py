import mujoco
import numpy as np
from PIL import Image

from .engine import scene


def save_frame(layout, result, path):
    """Рисует последний кадр: пол, паллету, стенку, картон и коробки."""
    layout = dict(layout, boxes=result['boxes'], sheets=result['sheets'])
    count = len(layout['boxes'])
    model, data, _ = scene(layout, count, count, 1 / 240)
    model.vis.global_.offwidth = 1200
    model.vis.global_.offheight = 1000
    model.vis.headlight.ambient[:] = [.7, .7, .7]
    model.vis.headlight.diffuse[:] = [.7, .7, .7]
    for index in range(count):
        escaped = layout['boxes'][index]['id'] in result['escaped_box_ids']
        model.geom(f'fixed_{index}').rgba = [.9, .3, .15, 1] if escaped else [.4, .65, .8, 1]
    model.geom('pallet').rgba = [.65, .5, .3, 1]
    model.geom('wall').rgba = [.4, .45, .5, 1]

    boxes = np.asarray([item['box'] for item in layout['boxes']]) / 1000
    lower = np.minimum(boxes[:, :3].min(axis=0), [0, 0, -.05])
    upper = np.maximum((boxes[:, :3] + boxes[:, 3:]).max(axis=0),
                       [layout['pallet']['length'] / 1000, layout['pallet']['width'] / 1000, 1])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (lower + upper) / 2
    camera.distance = np.linalg.norm(upper - lower) * 1.5
    camera.azimuth = 135
    camera.elevation = -30

    with mujoco.Renderer(model, height=1000, width=1200) as renderer:
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(path)
