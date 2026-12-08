"""Create Metal buffers whose only owner is the Python proxy.

``-[MTLDevice newBuffer...]`` returns a reference its caller owns. PyObjC before
13.0 treats that return as borrowed and retains it again, so dropping the proxy
never frees the buffer (ronaldoussoren/pyobjc#690; no fixed 12.x release exists,
and 13.x needs Python 3.11). A host launch that wraps page-aligned tensors makes
one such buffer per operand per call.

The constructors here do not rely on what the bridge believes about ``new``
methods. They send the message through ``objc_msgSend``, which hands back the
one reference the method family gives its caller; make a proxy for that
pointer, which takes a reference of its own; and release the caller's. The
proxy is then the single owner on every PyObjC version, and Metal's command
buffer keeps what it binds for as long as a command may use it.

A device that is not an Objective-C object (a substitute supplied by a caller
or a test) is called through its own methods, as before.
"""

import ctypes
from threading import Lock

_lock = Lock()
_runtime = None


def _load():
    global _runtime
    with _lock:
        if _runtime is None:
            import objc

            lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            lib.sel_registerName.restype = ctypes.c_void_p
            lib.sel_registerName.argtypes = [ctypes.c_char_p]
            lib.objc_release.restype = None
            lib.objc_release.argtypes = [ctypes.c_void_p]
            pointer, size = ctypes.c_void_p, ctypes.c_size_t
            send = ("objc_msgSend", lib)
            _runtime = (
                objc,
                lib.objc_release,
                # id, SEL, then the method's own arguments; NSUInteger is size_t on every macOS ABI.
                (
                    ctypes.CFUNCTYPE(pointer, pointer, pointer, pointer, size, size, pointer)(send),
                    lib.sel_registerName(b"newBufferWithBytesNoCopy:length:options:deallocator:"),
                ),
                (
                    ctypes.CFUNCTYPE(pointer, pointer, pointer, size, size)(send),
                    lib.sel_registerName(b"newBufferWithLength:options:"),
                ),
                (
                    ctypes.CFUNCTYPE(pointer, pointer, pointer, ctypes.c_char_p, size, size)(send),
                    lib.sel_registerName(b"newBufferWithBytes:length:options:"),
                ),
            )
    return _runtime


def _adopt(objc, release, pointer):
    """Proxy for the owned reference ``pointer``; ``None`` for Metal's nil."""
    if not pointer:
        return None
    try:
        return objc.objc_object(c_void_p=ctypes.c_void_p(pointer))
    finally:
        # The proxy holds its own reference; this drops the one the method returned.
        release(pointer)


def no_copy(device, view, nbytes, options):
    """``newBufferWithBytesNoCopy:length:options:deallocator:`` over the ctypes array ``view``, no deallocator."""
    objc, release, (send, selector), _, _ = _runtime or _load()
    if not isinstance(device, objc.objc_object):
        return device.newBufferWithBytesNoCopy_length_options_deallocator_(view, nbytes, options, None)
    if ctypes.sizeof(view) < nbytes:
        # The bridge checked this from the buffer it was handed; the raw call cannot.
        raise ValueError(f"cannot wrap {nbytes} bytes of a {ctypes.sizeof(view)}-byte view")
    return _adopt(objc, release, send(objc.pyobjc_id(device), selector, ctypes.addressof(view), nbytes, options, None))


def with_length(device, nbytes, options):
    """``newBufferWithLength:options:``."""
    objc, release, _, (send, selector), _ = _runtime or _load()
    if not isinstance(device, objc.objc_object):
        return device.newBufferWithLength_options_(nbytes, options)
    return _adopt(objc, release, send(objc.pyobjc_id(device), selector, nbytes, options))


def with_bytes(device, data, nbytes, options):
    """``newBufferWithBytes:length:options:``; Metal copies ``nbytes`` from ``data`` before returning."""
    objc, release, _, _, (send, selector) = _runtime or _load()
    if not isinstance(device, objc.objc_object):
        return device.newBufferWithBytes_length_options_(data, nbytes, options)
    source = data if type(data) is bytes else memoryview(data).tobytes()
    if len(source) < nbytes:
        raise ValueError(f"Metal buffer data holds {len(source)} bytes, fewer than the {nbytes} requested")
    return _adopt(objc, release, send(objc.pyobjc_id(device), selector, source, nbytes, options))
