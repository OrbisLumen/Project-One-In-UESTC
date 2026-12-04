"""Capture the DonkeySim desktop window for the local cockpit."""

import ctypes
from ctypes import wintypes
from pathlib import PureWindowsPath
import platform
import sys
from threading import Condition
from time import monotonic


LOCAL_CAPTURE = sys.platform == "win32" and platform.machine() == "AMD64"


def find_donkeysim_window():
    """Find a visible Unity window owned by the DonkeySim executable."""
    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = (callback, wintypes.LPARAM)
    user.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user.IsWindowVisible.argtypes = user.IsIconic.argtypes = (wintypes.HWND,)
    user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                  ctypes.POINTER(wintypes.DWORD))
    target = None

    @callback
    def visit(hwnd, _lparam):
        nonlocal target
        if not user.IsWindowVisible(hwnd) or user.IsIconic(hwnd):
            return True
        window_class = ctypes.create_unicode_buffer(64)
        user.GetClassNameW(hwnd, window_class, len(window_class))
        if window_class.value != "UnityWndClass":
            return True
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        process = kernel.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return True
        try:
            path = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(path))
            if kernel.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
                if PureWindowsPath(path.value).name.casefold() == "donkey_sim.exe":
                    target = hwnd
                    return False
        finally:
            kernel.CloseHandle(process)
        return True

    user.EnumWindows(visit, 0)
    return target


def capture_frames(hwnd):
    """Yield JPEGs from one capture session, keeping only the latest frame."""
    import cv2
    from windows_capture import WindowsCapture

    capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
    changed = Condition()
    latest = None
    closed = False
    next_frame = 0.0

    @capture.event
    def on_frame_arrived(frame, _control):
        nonlocal latest, next_frame
        now = monotonic()
        if now < next_frame:
            return
        next_frame = max(now, next_frame + 1 / 30)
        success, jpeg = cv2.imencode(".jpg", frame.frame_buffer, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if success:
            with changed:
                latest = jpeg.tobytes()
                changed.notify()

    @capture.event
    def on_closed():
        nonlocal closed
        with changed:
            closed = True
            changed.notify()

    control = capture.start_free_threaded()
    sent = None
    try:
        while True:
            with changed:
                if not changed.wait_for(lambda: closed or latest is not sent, timeout=5):
                    raise TimeoutError("No frames received from the DonkeySim window.")
                if closed:
                    return
                sent = latest
            yield sent
    finally:
        control.stop()
