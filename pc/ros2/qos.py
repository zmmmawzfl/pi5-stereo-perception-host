"""macOS 线程 QoS 实验辅助：只调用 pthread QoS，不改算法、不做生产默认。"""
from __future__ import annotations

import ctypes
import sys

# sys/qos.h 的 qos_class_t 常量；USER_INITIATED 在 Apple 语义里高于 DEFAULT/UTILITY。
QOS_CLASSES = {
    "background": 0x09,
    "utility": 0x11,
    "default": 0x15,
    "user-initiated": 0x19,
    "user-interactive": 0x21,
}


def qos_class_code(name: str) -> int:
    try:
        return QOS_CLASSES[name]
    except KeyError as exc:
        raise ValueError(f"未知 macOS QoS class: {name!r}") from exc


def qos_class_name(code: int) -> str:
    for name, value in QOS_CLASSES.items():
        if value == code:
            return f"{name}(0x{code:02x})"
    return f"0x{code:02x}"


def _load_libsystem():
    if sys.platform != "darwin":
        return None
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    lib.pthread_self.restype = ctypes.c_void_p
    lib.pthread_get_qos_class_np.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int)
    ]
    lib.pthread_get_qos_class_np.restype = ctypes.c_int
    lib.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint, ctypes.c_int]
    lib.pthread_set_qos_class_self_np.restype = ctypes.c_int
    return lib


def get_thread_qos():
    """返回 (qos_class, relative_priority)；非 Darwin 返回 None。"""
    lib = _load_libsystem()
    if lib is None:
        return None
    qos_class = ctypes.c_uint()
    rel = ctypes.c_int()
    rc = lib.pthread_get_qos_class_np(lib.pthread_self(), ctypes.byref(qos_class), ctypes.byref(rel))
    if rc:
        raise OSError(rc, "pthread_get_qos_class_np")
    return int(qos_class.value), int(rel.value)


def set_thread_qos(name: str) -> dict:
    """把调用线程的 QoS 设为 name，返回变更前后的 class 与 relative priority。

    这是 *self* 接口，只对当前线程生效；不会改动其它线程或队列。实验结束不恢复
    （线程随后退出）；它也不修改 OpenCV 的 GCD queue 的 QoS。
    """
    code = qos_class_code(name)
    lib = _load_libsystem()
    if lib is None:
        raise OSError("macOS pthread QoS 只可能在 Darwin 上设置")
    before = get_thread_qos()
    rc = lib.pthread_set_qos_class_self_np(ctypes.c_uint(code), ctypes.c_int(0))
    if rc:
        raise OSError(rc, f"pthread_set_qos_class_self_np({name})")
    after = get_thread_qos()
    assert before is not None and after is not None
    return {
        "name": name, "code": code,
        "before": before[0], "before_relative_priority": before[1],
        "after": after[0], "after_relative_priority": after[1],
    }
