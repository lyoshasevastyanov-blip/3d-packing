"""MuJoCo: проверка блоков между листами, затем фиксация в исходных координатах."""
from time import perf_counter

import mujoco
import numpy as np


FRICTION = .38
WOOD_FRICTION = .45
SOLVER_ITERATIONS = 40
SHEET_THICKNESS = 1


def numbers(values):
    """Записывает числовой вектор в атрибут MJCF."""
    return ' '.join(str(float(value)) for value in values)


def geometry(box, name, friction=FRICTION, quaternion=(1, 0, 0, 0)):
    """Создаёт статическую геометрию из [x,y,z,dx,dy,dz] в миллиметрах."""
    box = np.asarray(box, dtype=float) / 1000
    return (f'<geom name="{name}" type="box" pos="{numbers(box[:3] + box[3:] / 2)}" '
            f'size="{numbers(box[3:] / 2)}" friction="{friction} 0 0" quat="{numbers(quaternion)}"/>')


def scene(layout, fixed, end, time_step):
    """Нижний блок и картон в worldbody не сталкиваются между собой; новые коробки свободны."""
    length, width = layout['pallet']['length'], layout['pallet']['width']
    xml = [f'<mujoco><option timestep="{time_step}" gravity="0 0 -9.80665" '
           f'integrator="implicitfast" solver="Newton" jacobian="sparse" '
           f'iterations="{SOLVER_ITERATIONS}" tolerance="1e-7"/>'
           '<default><geom condim="3" friction=".38 0 0" solref=".02 1" '
           'solimp=".9 .95 .001" margin="0"/></default><worldbody>']
    xml.append(f'<geom name="floor" type="plane" pos="0 0 -.05" size="5 5 .1" '
               f'friction="{WOOD_FRICTION} 0 0" rgba=".8 .82 .85 1"/>')
    xml.append(geometry([0, 0, -50, length, width, 50], 'pallet', WOOD_FRICTION))
    xml.append(geometry(layout['wall']['box'], 'wall', WOOD_FRICTION))
    for index, item in enumerate(layout['boxes'][:end]):
        box = np.asarray(item['box'], dtype=float) / 1000
        quat = numbers(item.get('quaternion', [1, 0, 0, 0]))
        if index < fixed:
            xml.append(geometry(item['box'], f'fixed_{index}', quaternion=item.get('quaternion', [1, 0, 0, 0])))
        else:
            xml.append(f'<body name="box_{index}" pos="{numbers(box[:3] + box[3:] / 2)}" quat="{quat}">'
                       f'<freejoint/><geom type="box" size="{numbers(box[3:] / 2)}" '
                       f'mass="{item["mass_kg"]}"/></body>')
    for index, sheet in enumerate(layout['sheets']):
        if sheet['after'] <= fixed:
            x0, y0, x1, y1 = sheet['rect']
            xml.append(geometry([x0, y0, sheet['z'] - SHEET_THICKNESS,
                                 x1 - x0, y1 - y0, SHEET_THICKNESS], f'sheet_{index}'))
    xml.append('</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(''.join(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = np.array([model.body(f'box_{index}').id for index in range(fixed, end)])
    return model, data, ids


def simulate(layout, seconds, time_step):
    """Проверяет центр масс на каждом шаге и сохраняет только последний кадр последнего блока."""
    count = len(layout['boxes'])
    boundaries = sorted({sheet['after'] for sheet in layout['sheets']} | {count})
    bounds = np.array([layout['pallet']['length'], layout['pallet']['width']]) / 1000
    fixed, checked = 0, 0
    stages, escaped, final = [], [], []
    active_sheets = []
    steps = int(np.ceil(seconds / time_step))
    for end in boundaries:
        if end <= fixed:
            continue
        started = perf_counter()
        model, data, ids = scene(layout, fixed, end, time_step)
        outside = np.zeros(len(ids), dtype=bool)
        for step in range(steps + 1):
            centers = data.xipos[ids, :2]
            outside |= ((centers < 0) | (centers > bounds)).any(axis=1)
            if step == steps:
                break
            mujoco.mj_step(model, data)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            if not np.isfinite(data.qpos).all() or data.warning.number[
                    [int(mujoco.mjtWarning.mjWARN_BADQPOS), int(mujoco.mjtWarning.mjWARN_BADQVEL),
                     int(mujoco.mjtWarning.mjWARN_BADQACC)]].any():
                raise ValueError('MuJoCo: численно недостоверное состояние.')

        final = [dict(item) for item in layout['boxes'][:end]]
        for index, body in zip(range(fixed, end), ids):
            size = np.array(final[index]['box'][3:])
            final[index]['box'] = [*(data.xpos[body] * 1000 - size / 2), *size]
            final[index]['quaternion'] = data.xquat[body].tolist()
        active_sheets = [sheet for sheet in layout['sheets'] if sheet['after'] <= fixed]
        escaped.extend(layout['boxes'][fixed + index]['id'] for index in np.flatnonzero(outside))
        stages.append(dict(first_box=fixed + 1, last_box=end, fixed_boxes=fixed,
                           dynamic_boxes=end - fixed, passed=not outside.any(),
                           simulated_seconds=float(data.time), seconds=perf_counter() - started))
        checked = end
        fixed = end
    return dict(passed=not escaped, escaped_box_ids=escaped, checked_boxes=checked,
                requested_boxes=count, stages=stages, boxes=final, sheets=active_sheets)
