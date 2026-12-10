"""Screen capture backends for `autotft_bridge` (PLAN_v3.0 §8.2).

Strictly OS-level screen frame acquisition (Windows DXGI Desktop Duplication with
automatic Win32 GDI `BitBlt` fallback) plus `CallbackFrameSource` for headless
virtual-client testing. Zero process memory reading, zero DLL injection.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

from PIL import Image

from .contracts import FrameBuffer, Rect, ScreenCaptureBackend

# ---------------------------------------------------------------------------
# Win32 / COM / DXGI / D3D11 ABI Constants & Structs (Windows x64)
# ---------------------------------------------------------------------------

S_OK = 0
DXGI_ERROR_WAIT_TIMEOUT = -2005270489  # 0x887A0027
DXGI_ERROR_ACCESS_LOST = -2005270490  # 0x887A0026
DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002

D3D_DRIVER_TYPE_HARDWARE = 1
D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
D3D_FEATURE_LEVEL_11_0 = 0xB000
D3D11_SDK_VERSION = 7
D3D11_USAGE_STAGING = 3
D3D11_CPU_ACCESS_READ = 0x20000
D3D11_MAP_READ = 1

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_string(cls, text: str) -> "GUID":
        cleaned = text.strip("{}")
        p = cleaned.split("-")
        d1 = int(p[0], 16)
        d2 = int(p[1], 16)
        d3 = int(p[2], 16)
        tail = bytes.fromhex(p[3] + p[4])
        return cls(d1, d2, d3, (ctypes.c_ubyte * 8)(*tail))


IID_IDXGIDevice = GUID.from_string("54ec77fa-1377-44e6-8c32-88fd5f44c84c")
IID_IDXGIOutput1 = GUID.from_string("00cddea8-939b-4b83-a340-a685226666cc")
IID_ID3D11Texture2D = GUID.from_string("6f15aaf2-d208-4e89-9ab4-489535d34f9c")


class DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [("Count", ctypes.c_uint32), ("Quality", ctypes.c_uint32)]


class D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_uint32),
        ("Height", ctypes.c_uint32),
        ("MipLevels", ctypes.c_uint32),
        ("ArraySize", ctypes.c_uint32),
        ("Format", ctypes.c_uint32),
        ("SampleDesc", DXGI_SAMPLE_DESC),
        ("Usage", ctypes.c_uint32),
        ("BindFlags", ctypes.c_uint32),
        ("CPUAccessFlags", ctypes.c_uint32),
        ("MiscFlags", ctypes.c_uint32),
    ]


class D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", ctypes.c_uint32),
        ("DepthPitch", ctypes.c_uint32),
    ]


class DXGI_OUTDUPL_FRAME_INFO(ctypes.Structure):
    _fields_ = [
        ("LastPresentTime", ctypes.c_int64),
        ("LastMouseUpdateTime", ctypes.c_int64),
        ("AccumulatedFrames", ctypes.c_uint32),
        ("RectsCoalesced", ctypes.c_int32),
        ("ProtectedContentMaskedOut", ctypes.c_int32),
        ("PointerPosX", ctypes.c_int32),
        ("PointerPosY", ctypes.c_int32),
        ("PointerVisible", ctypes.c_int32),
        ("TotalMetadataBufferSize", ctypes.c_uint32),
        ("PointerShapeBufferSize", ctypes.c_uint32),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def _com_call(ptr: ctypes.c_void_p, vtbl_index: int, restype: type, argtypes: list[type], *args: object) -> object:
    if not ptr or not ptr.value:
        raise RuntimeError("Attempted COM call on null interface pointer")
    vtbl_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_addr = vtbl_ptr[vtbl_index]
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return fn_type(fn_addr)(ptr, *args)


def _com_release(ptr: ctypes.c_void_p | None) -> None:
    if ptr and ptr.value:
        try:
            _com_call(ptr, 2, ctypes.c_ulong, [])
        except Exception:
            pass
        ptr.value = None


def _com_qi(ptr: ctypes.c_void_p, iid: GUID) -> ctypes.c_void_p:
    out = ctypes.c_void_p()
    hr = int(
        _com_call(
            ptr,
            0,
            ctypes.c_long,
            [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
            ctypes.byref(iid),
            ctypes.byref(out),
        )
    )
    if hr < 0 or not out.value:
        raise OSError(f"COM QueryInterface failed: hr=0x{hr & 0xFFFFFFFF:08X}")
    return out


# ---------------------------------------------------------------------------
# GDI BitBlt Capture Backend (Reliable Win32 Fallback)
# ---------------------------------------------------------------------------


class GdiBitBltCapture:
    """Win32 GDI `GetDC` + `BitBlt` + `GetDIBits` screen capture backend."""

    def __init__(
        self,
        region: Rect | None = None,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("GdiBitBltCapture is only available on Windows")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._user32.GetDC.argtypes = [wintypes.HWND]
        self._user32.GetDC.restype = wintypes.HDC
        self._user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        self._user32.ReleaseDC.restype = ctypes.c_int
        self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        self._user32.GetSystemMetrics.restype = ctypes.c_int
        self._gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        self._gdi32.CreateCompatibleDC.restype = wintypes.HDC
        self._gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
        self._gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
        self._gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        self._gdi32.SelectObject.restype = wintypes.HGDIOBJ
        self._gdi32.BitBlt.argtypes = [
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.DWORD,
        ]
        self._gdi32.BitBlt.restype = wintypes.BOOL
        self._gdi32.GetDIBits.argtypes = [
            wintypes.HDC,
            wintypes.HBITMAP,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.c_void_p,
            ctypes.POINTER(BITMAPINFO),
            wintypes.UINT,
        ]
        self._gdi32.GetDIBits.restype = ctypes.c_int
        self._gdi32.DeleteDC.argtypes = [wintypes.HDC]
        self._gdi32.DeleteDC.restype = wintypes.BOOL
        self._gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        self._gdi32.DeleteObject.restype = wintypes.BOOL

        self._region = region
        self._target_size = target_size
        self._frame_seq = 0
        self._closed = False

        if region is not None:
            self._src_x, self._src_y, self._w, self._h = region.x, region.y, region.w, region.h
        else:
            self._src_x = 0
            self._src_y = 0
            self._w = int(self._user32.GetSystemMetrics(0)) or 1920
            self._h = int(self._user32.GetSystemMetrics(1)) or 1080

        self._hdc_screen = self._user32.GetDC(0)
        if not self._hdc_screen:
            raise RuntimeError("Win32 GetDC(0) failed")
        self._hdc_mem = self._gdi32.CreateCompatibleDC(self._hdc_screen)
        self._hbitmap = self._gdi32.CreateCompatibleBitmap(self._hdc_screen, self._w, self._h)
        if not self._hdc_mem or not self._hbitmap:
            self.close()
            raise RuntimeError("Failed to allocate GDI compatible DC/bitmap")
        self._old_obj = self._gdi32.SelectObject(self._hdc_mem, self._hbitmap)

        self._bmi = BITMAPINFO()
        self._bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        self._bmi.bmiHeader.biWidth = self._w
        self._bmi.bmiHeader.biHeight = -self._h  # top-down DIB
        self._bmi.bmiHeader.biPlanes = 1
        self._bmi.bmiHeader.biBitCount = 32
        self._bmi.bmiHeader.biCompression = BI_RGB
        self._raw_buf = (ctypes.c_ubyte * (self._w * self._h * 4))()

    @property
    def backend_name(self) -> str:
        return "gdi_bitblt"

    def capture(self) -> FrameBuffer:
        if self._closed:
            raise RuntimeError("GdiBitBltCapture has been closed")
        ok = self._gdi32.BitBlt(
            self._hdc_mem,
            0,
            0,
            self._w,
            self._h,
            self._hdc_screen,
            self._src_x,
            self._src_y,
            SRCCOPY,
        )
        if not ok:
            err = ctypes.get_last_error()
            raise OSError(f"Win32 GDI BitBlt failed (winerr={err}; desktop may be locked or headless)")
        lines = self._gdi32.GetDIBits(
            self._hdc_mem,
            self._hbitmap,
            0,
            self._h,
            ctypes.byref(self._raw_buf),
            ctypes.byref(self._bmi),
            DIB_RGB_COLORS,
        )
        if lines == 0:
            raise RuntimeError("Win32 GDI GetDIBits failed")

        img = Image.frombuffer("RGB", (self._w, self._h), self._raw_buf, "raw", "BGRX", 0, 1)
        out_w, out_h = self._w, self._h
        if self._target_size is not None and self._target_size != (self._w, self._h):
            img = img.resize(self._target_size, Image.Resampling.BILINEAR)
            out_w, out_h = self._target_size
        rgb = img.tobytes()
        self._frame_seq += 1
        return FrameBuffer(
            width=out_w,
            height=out_h,
            rgb_bytes=rgb,
            timestamp_monotonic=time.monotonic(),
            frame_seq=self._frame_seq,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "_hdc_mem", None):
            if getattr(self, "_old_obj", None):
                self._gdi32.SelectObject(self._hdc_mem, self._old_obj)
            self._gdi32.DeleteDC(self._hdc_mem)
            self._hdc_mem = None
        if getattr(self, "_hbitmap", None):
            self._gdi32.DeleteObject(self._hbitmap)
            self._hbitmap = None
        if getattr(self, "_hdc_screen", None):
            self._user32.ReleaseDC(0, self._hdc_screen)
            self._hdc_screen = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# DXGI Desktop Duplication Backend (Target <5ms, Auto GDI Fallback)
# ---------------------------------------------------------------------------


class DxgiScreenCapture:
    """Windows DXGI 1.2 Desktop Duplication backend with graceful GDI fallback.

    Uses `d3d11.dll` (`D3D11CreateDevice`) -> `IDXGIDevice` -> `IDXGIAdapter` ->
    `IDXGIOutput1::DuplicateOutput` -> `ID3D11Texture2D` staging copy -> RGB24
    `FrameBuffer`. When DXGI Desktop Duplication is unavailable (headless session,
    RDP without GPU duplication, Session 0) and `allow_gdi_fallback=True`, it
    transparently falls back to `GdiBitBltCapture`.
    """

    def __init__(
        self,
        output_index: int = 0,
        acquire_timeout_ms: int = 4,
        region: Rect | None = None,
        target_size: tuple[int, int] | None = None,
        allow_gdi_fallback: bool = True,
    ) -> None:
        self._output_index = output_index
        self._acquire_timeout_ms = acquire_timeout_ms
        self._region = region
        self._target_size = target_size
        self._allow_gdi_fallback = allow_gdi_fallback
        self._closed = False
        self._frame_seq = 0

        self._device: ctypes.c_void_p | None = None
        self._context: ctypes.c_void_p | None = None
        self._duplication: ctypes.c_void_p | None = None
        self._staging: ctypes.c_void_p | None = None
        self._staging_dims: tuple[int, int, int] | None = None  # (w, h, fmt)
        self._last_rgb: bytes | None = None
        self._last_dims: tuple[int, int] | None = None
        self._fallback: GdiBitBltCapture | None = None
        self._init_error: str | None = None

        if sys.platform != "win32":
            raise RuntimeError("DxgiScreenCapture requires Windows")

        try:
            self._init_dxgi()
        except Exception as exc:
            self._init_error = str(exc)
            self._release_dxgi()
            if not allow_gdi_fallback:
                raise
            self._fallback = GdiBitBltCapture(region=region, target_size=target_size)

    @property
    def backend_name(self) -> str:
        if self._fallback is not None:
            return "dxgi_fallback_gdi"
        return "dxgi_desktop_duplication"

    @property
    def using_fallback(self) -> bool:
        return self._fallback is not None

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def _init_dxgi(self) -> None:
        d3d11 = ctypes.windll.d3d11
        d3d11.D3D11CreateDevice.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        d3d11.D3D11CreateDevice.restype = ctypes.c_long

        feature_levels = (ctypes.c_uint32 * 1)(D3D_FEATURE_LEVEL_11_0)
        chosen_fl = ctypes.c_uint32(0)
        device = ctypes.c_void_p()
        context = ctypes.c_void_p()

        hr = int(
            d3d11.D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                feature_levels,
                1,
                D3D11_SDK_VERSION,
                ctypes.byref(device),
                ctypes.byref(chosen_fl),
                ctypes.byref(context),
            )
        )
        if hr < 0 or not device.value or not context.value:
            raise OSError(f"D3D11CreateDevice failed: hr=0x{hr & 0xFFFFFFFF:08X}")
        self._device = device
        self._context = context

        dxgi_device = _com_qi(device, IID_IDXGIDevice)
        adapter = ctypes.c_void_p()
        output = ctypes.c_void_p()
        output1: ctypes.c_void_p | None = None
        try:
            # IDXGIDevice::GetAdapter (vtbl 7)
            hr = int(_com_call(dxgi_device, 7, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(adapter)))
            if hr < 0 or not adapter.value:
                raise OSError(f"IDXGIDevice::GetAdapter failed: hr=0x{hr & 0xFFFFFFFF:08X}")

            # IDXGIAdapter::EnumOutputs (vtbl 7)
            hr = int(
                _com_call(
                    adapter,
                    7,
                    ctypes.c_long,
                    [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)],
                    self._output_index,
                    ctypes.byref(output),
                )
            )
            if hr < 0 or not output.value:
                raise OSError(f"IDXGIAdapter::EnumOutputs({self._output_index}) failed: hr=0x{hr & 0xFFFFFFFF:08X}")

            output1 = _com_qi(output, IID_IDXGIOutput1)
            duplication = ctypes.c_void_p()
            # IDXGIOutput1::DuplicateOutput (vtbl 22)
            hr = int(
                _com_call(
                    output1,
                    22,
                    ctypes.c_long,
                    [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                    device,
                    ctypes.byref(duplication),
                )
            )
            if hr < 0 or not duplication.value:
                raise OSError(f"IDXGIOutput1::DuplicateOutput failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            self._duplication = duplication
        finally:
            _com_release(output1)
            _com_release(output)
            _com_release(adapter)
            _com_release(dxgi_device)

    def _ensure_staging_texture(self, src_desc: D3D11_TEXTURE2D_DESC) -> None:
        key = (int(src_desc.Width), int(src_desc.Height), int(src_desc.Format))
        if self._staging is not None and self._staging_dims == key:
            return
        _com_release(self._staging)
        self._staging = None

        desc = D3D11_TEXTURE2D_DESC()
        desc.Width = src_desc.Width
        desc.Height = src_desc.Height
        desc.MipLevels = 1
        desc.ArraySize = 1
        desc.Format = src_desc.Format
        desc.SampleDesc = DXGI_SAMPLE_DESC(1, 0)
        desc.Usage = D3D11_USAGE_STAGING
        desc.BindFlags = 0
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ
        desc.MiscFlags = 0

        staging = ctypes.c_void_p()
        # ID3D11Device::CreateTexture2D (vtbl 5)
        assert self._device is not None
        hr = int(
            _com_call(
                self._device,
                5,
                ctypes.c_long,
                [ctypes.POINTER(D3D11_TEXTURE2D_DESC), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                ctypes.byref(desc),
                None,
                ctypes.byref(staging),
            )
        )
        if hr < 0 or not staging.value:
            raise OSError(f"CreateTexture2D(staging) failed: hr=0x{hr & 0xFFFFFFFF:08X}")
        self._staging = staging
        self._staging_dims = key

    def _seed_initial_frame_from_gdi(self) -> FrameBuffer:
        tmp = GdiBitBltCapture(region=self._region, target_size=self._target_size)
        try:
            fb = tmp.capture()
            self._last_rgb = bytes(fb.rgb_bytes)
            self._last_dims = (fb.width, fb.height)
            self._frame_seq += 1
            return FrameBuffer(
                width=fb.width,
                height=fb.height,
                rgb_bytes=self._last_rgb,
                timestamp_monotonic=fb.timestamp_monotonic,
                frame_seq=self._frame_seq,
            )
        finally:
            tmp.close()

    def capture(self) -> FrameBuffer:
        if self._closed:
            raise RuntimeError("DxgiScreenCapture has been closed")
        if self._fallback is not None:
            return self._fallback.capture()
        assert self._duplication is not None and self._context is not None

        frame_info = DXGI_OUTDUPL_FRAME_INFO()
        desktop_res = ctypes.c_void_p()
        # IDXGIOutputDuplication::AcquireNextFrame (vtbl 8)
        hr = int(
            _com_call(
                self._duplication,
                8,
                ctypes.c_long,
                [ctypes.c_uint32, ctypes.POINTER(DXGI_OUTDUPL_FRAME_INFO), ctypes.POINTER(ctypes.c_void_p)],
                self._acquire_timeout_ms,
                ctypes.byref(frame_info),
                ctypes.byref(desktop_res),
            )
        )
        if hr == DXGI_ERROR_WAIT_TIMEOUT:
            if self._last_rgb is not None and self._last_dims is not None:
                self._frame_seq += 1
                return FrameBuffer(
                    width=self._last_dims[0],
                    height=self._last_dims[1],
                    rgb_bytes=self._last_rgb,
                    timestamp_monotonic=time.monotonic(),
                    frame_seq=self._frame_seq,
                )
            return self._seed_initial_frame_from_gdi()

        if hr == DXGI_ERROR_ACCESS_LOST:
            self._release_dxgi()
            if self._allow_gdi_fallback:
                self._fallback = GdiBitBltCapture(region=self._region, target_size=self._target_size)
                return self._fallback.capture()
            raise OSError("DXGI_ERROR_ACCESS_LOST during AcquireNextFrame")

        if hr < 0 or not desktop_res.value:
            raise OSError(f"AcquireNextFrame failed: hr=0x{hr & 0xFFFFFFFF:08X}")

        tex: ctypes.c_void_p | None = None
        mapped_ok = False
        try:
            tex = _com_qi(desktop_res, IID_ID3D11Texture2D)
            src_desc = D3D11_TEXTURE2D_DESC()
            # ID3D11Texture2D::GetDesc (vtbl 10)
            _com_call(tex, 10, None, [ctypes.POINTER(D3D11_TEXTURE2D_DESC)], ctypes.byref(src_desc))
            self._ensure_staging_texture(src_desc)
            assert self._staging is not None

            # ID3D11DeviceContext::CopyResource (vtbl 47)
            _com_call(self._context, 47, None, [ctypes.c_void_p, ctypes.c_void_p], self._staging, tex)

            mapped = D3D11_MAPPED_SUBRESOURCE()
            # ID3D11DeviceContext::Map (vtbl 14)
            hr_map = int(
                _com_call(
                    self._context,
                    14,
                    ctypes.c_long,
                    [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(D3D11_MAPPED_SUBRESOURCE)],
                    self._staging,
                    0,
                    D3D11_MAP_READ,
                    0,
                    ctypes.byref(mapped),
                )
            )
            if hr_map < 0 or not mapped.pData:
                raise OSError(f"ID3D11DeviceContext::Map failed: hr=0x{hr_map & 0xFFFFFFFF:08X}")
            mapped_ok = True

            w = int(src_desc.Width)
            h = int(src_desc.Height)
            row_pitch = int(mapped.RowPitch)
            raw_view = (ctypes.c_ubyte * (row_pitch * h)).from_address(mapped.pData)
            img = Image.frombuffer("RGB", (w, h), raw_view, "raw", "BGRX", row_pitch, 1)
            if self._region is not None:
                r = self._region
                img = img.crop((r.x, r.y, r.x2, r.y2))
            if self._target_size is not None and img.size != self._target_size:
                img = img.resize(self._target_size, Image.Resampling.BILINEAR)
            rgb = img.tobytes()
            out_w, out_h = img.size
            self._last_rgb = rgb
            self._last_dims = (out_w, out_h)
            self._frame_seq += 1
            return FrameBuffer(
                width=out_w,
                height=out_h,
                rgb_bytes=rgb,
                timestamp_monotonic=time.monotonic(),
                frame_seq=self._frame_seq,
            )
        finally:
            if mapped_ok and self._context is not None and self._staging is not None:
                # ID3D11DeviceContext::Unmap (vtbl 15)
                _com_call(self._context, 15, None, [ctypes.c_void_p, ctypes.c_uint32], self._staging, 0)
            _com_release(tex)
            _com_release(desktop_res)
            if self._duplication is not None:
                # IDXGIOutputDuplication::ReleaseFrame (vtbl 14)
                _com_call(self._duplication, 14, ctypes.c_long, [])

    def _release_dxgi(self) -> None:
        _com_release(self._staging)
        self._staging = None
        self._staging_dims = None
        _com_release(self._duplication)
        self._duplication = None
        _com_release(self._context)
        self._context = None
        _com_release(self._device)
        self._device = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._release_dxgi()
        if self._fallback is not None:
            self._fallback.close()
            self._fallback = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Callback Frame Source (Headless / Virtual Client Capture)
# ---------------------------------------------------------------------------


class CallbackFrameSource:
    """`ScreenCaptureBackend` wrapping a callable returning a `FrameBuffer`."""

    def __init__(
        self,
        callback: Callable[[], FrameBuffer],
        name: str = "callback_virtual",
    ) -> None:
        self._callback = callback
        self._name = name
        self._closed = False

    @property
    def backend_name(self) -> str:
        return self._name

    def capture(self) -> FrameBuffer:
        if self._closed:
            raise RuntimeError("CallbackFrameSource has been closed")
        return self._callback()

    def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------------------
# Latency Benchmark Utility
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CaptureLatencyStats:
    backend_name: str
    frames: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    width: int
    height: int


def measure_capture_latency(
    backend: ScreenCaptureBackend,
    frames: int = 30,
) -> CaptureLatencyStats:
    """Benchmark capture latency across `frames` sequential captures."""
    if frames <= 0:
        raise ValueError("frames must be >= 1")
    # Warm-up 1 frame
    first = backend.capture()
    width, height = first.width, first.height
    latencies: list[float] = []
    for _ in range(frames):
        t0 = time.perf_counter()
        fb = backend.capture()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
        width, height = fb.width, fb.height
    latencies.sort()
    n = len(latencies)
    p50 = latencies[n // 2]
    p95 = latencies[min(n - 1, int(round(0.95 * (n - 1))))]
    return CaptureLatencyStats(
        backend_name=backend.backend_name,
        frames=n,
        mean_ms=sum(latencies) / n,
        p50_ms=p50,
        p95_ms=p95,
        max_ms=latencies[-1],
        width=width,
        height=height,
    )
