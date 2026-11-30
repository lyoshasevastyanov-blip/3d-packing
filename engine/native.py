import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import weakref
import numpy as np


DOUBLE = ct.POINTER(ct.c_double)
FLOAT = ct.POINTER(ct.c_float)


class Encoded(ct.Structure):
    _fields_ = [('candidates', FLOAT), ('internal', FLOAT), ('boxes', FLOAT),
                ('geometry', DOUBLE), ('count', ct.c_size_t),
                ('internal_count', ct.c_size_t), ('lookahead_count', ct.c_size_t)]


@lru_cache(maxsize=1)
def library():
    folder = Path(__file__).resolve().parent
    subprocess.run(['make', '-s', '-C', str(folder)], check=True)
    lib = ct.CDLL(str(folder / 'libpacking.so'))
    lib.engine_settings.argtypes = [DOUBLE]
    lib.engine_settings.restype = None
    lib.state_create.argtypes = [DOUBLE, ct.c_size_t, ct.c_double, ct.c_double]
    lib.state_create.restype = ct.c_void_p
    lib.state_clone.argtypes = [ct.c_void_p]
    lib.state_clone.restype = ct.c_void_p
    lib.state_delete.argtypes = [ct.c_void_p]
    lib.state_candidates.argtypes = [ct.c_void_p, ct.c_double, ct.POINTER(Encoded)]
    lib.state_place.argtypes = [ct.c_void_p, DOUBLE]
    lib.state_macs.argtypes = [ct.c_void_p, DOUBLE, ct.c_size_t, ct.c_double, DOUBLE]
    lib.state_macs.restype = None
    lib.state_base.argtypes = [ct.c_void_p, DOUBLE]
    lib.state_measure.argtypes = [ct.c_void_p, DOUBLE, DOUBLE]
    lib.state_bodies.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
    lib.state_bodies.restype = DOUBLE
    lib.state_ems.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
    lib.state_ems.restype = DOUBLE
    lib.state_cardboard.argtypes = [ct.c_void_p, ct.c_double]
    return lib


def pointer(array):
    return array.ctypes.data_as(DOUBLE)


def settings():
    values = np.empty(5, dtype=np.float64)
    library().engine_settings(pointer(values))
    return values.tolist()


LENGTH, WIDTH, HEIGHT, SUPPORT_EDGE, SUPPORT_INNER = settings()


class State:
    def __init__(self, queue, support=None):
        """Создаёт пустое состояние укладки с очередью коробок и порогами опоры."""
        self.queue = np.asarray(queue, dtype=np.float64).reshape(-1, 5)
        self.boxes = []
        self.sheets = []
        volumes = self.queue[:, :3].prod(axis=1)
        self.median_volume = np.sort(volumes)[len(volumes) // 2] if len(volumes) else 0
        if support is None:
            support = (SUPPORT_EDGE, SUPPORT_INNER)
        self.handle = library().state_create(pointer(self.queue), len(self.queue), *support)
        self.cleanup = weakref.finalize(self, library().state_delete, self.handle)

    @property
    def index(self):
        """Возвращает индекс следующей коробки в очереди, равный числу поставленных."""
        return len(self.boxes)

    def clone(self):
        """Создаёт независимую копию состояния для пробных постановок и доигровок."""
        other = State.__new__(State)
        other.queue = self.queue
        other.median_volume = self.median_volume
        other.boxes = self.boxes.copy()
        other.sheets = self.sheets.copy()
        other.handle = library().state_clone(self.handle)
        other.cleanup = weakref.finalize(other, library().state_delete, other.handle)
        return other

    def candidates(self, ceiling):
        """Возвращает допустимые постановки текущей коробки под потолком и признаки для скореров."""
        output = Encoded()
        library().state_candidates(self.handle, ceiling, ct.byref(output))
        n = output.count
        def copy_buffer(ptr, rows, columns):
            if not rows:
                return np.empty((0, columns), dtype=np.float32)
            return np.ctypeslib.as_array(ptr, shape=(rows * columns,)).reshape(rows, columns).copy()
        upcoming = copy_buffer(output.boxes, 6, 7)
        features = dict(
            candidates=copy_buffer(output.candidates, n, 19),
            candidate_mask=np.ones(n, bool),
            internal=copy_buffer(output.internal, 30, 9),
            internal_mask=np.arange(30) < output.internal_count,
            current=upcoming[0], lookahead=upcoming[1:],
            lookahead_mask=np.arange(5) < output.lookahead_count,
        )
        features['small'] = self.queue[self.index, :3].prod() < self.median_volume
        return copy_buffer(output.geometry, n, 6), features

    def place(self, box):
        """Ставит текущую коробку в выбранную позицию и обновляет свободное пространство."""
        box = np.ascontiguousarray(box, dtype=np.float64)
        item = self.queue[self.index]
        library().state_place(self.handle, pointer(box))
        self.boxes.append(dict(id=int(item[4]), box=box.tolist(), mass_kg=float(item[3])))

    def macs(self, candidates, ceiling):
        """Возвращает MACS-скоры пробных постановок, сохраняя исходное состояние."""
        candidates = np.ascontiguousarray(candidates, dtype=np.float64).reshape(-1, 6)
        scores = np.empty(len(candidates), dtype=np.float64)
        library().state_macs(self.handle, pointer(candidates), len(candidates), ceiling, pointer(scores))
        return scores

    def base(self):
        """Возвращает исходные объёмы и число коробок для отсчёта метрик нового уровня."""
        values = np.empty(19, dtype=np.float64)
        library().state_base(self.handle, pointer(values))
        return values

    def measure(self, base=None):
        """Вычисляет метрики уровня, общий верх, объём коробок и максимальный объём EMS до верха."""
        if base is None:
            base = np.zeros(19)
        values = np.empty(7, dtype=np.float64)
        library().state_measure(self.handle, pointer(base), pointer(values))
        return dict(density=float(values[0]), count=int(values[1]),
                    corner_density=float(values[2]), top=float(values[3]), volume=float(values[4]),
                    max_ems_volume=float(values[5]), strip_density=float(values[6]))

    def bodies(self):
        """Возвращает геометрию активных тел: коробок и виртуального основания из картона."""
        count = ct.c_size_t()
        data = library().state_bodies(self.handle, ct.byref(count))
        if not count.value:
            return np.empty((0, 6))
        return np.ctypeslib.as_array(data, shape=(count.value * 6,)).reshape(-1, 6).copy()

    def ems(self):
        """Возвращает свободные EMS в формате [x0, y0, z0, x1, y1, z1]."""
        count = ct.c_size_t()
        data = library().state_ems(self.handle, ct.byref(count))
        if not count.value:
            return np.empty((0, 6))
        return np.ctypeslib.as_array(data, shape=(count.value * 6,)).reshape(-1, 6).copy()

    def add_cardboard(self, height):
        """Добавляет картон на заданной высоте и перестраивает свободное пространство над ним."""
        library().state_cardboard(self.handle, height)
        self.sheets.append(dict(after=self.index, rect=[0, 0, LENGTH, WIDTH], z=float(height)))
