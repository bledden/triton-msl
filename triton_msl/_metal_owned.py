"""Create Metal objects whose only owner is the Python proxy.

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

The same holds for the other objects the backend makes with ``new`` methods:
the command queue, and each kernel's library, function and pipeline state.

A device or library that is not an Objective-C object (a substitute supplied
by a caller or a test) is called through its own methods, as before.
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


_contents = None


def contents(buffer, nbytes):
    """A writable view of the first ``nbytes`` of a shared buffer's memory.

    ``buffer.contents().as_buffer(n)`` leaks one Python object per call on PyObjC
    before 13.0 (two on 12.2.2), and a host launch makes that call for every
    copied operand, scalar and copy-back. Reading the ``contents`` pointer
    directly leaves nothing behind and is several times cheaper. The view does
    not keep ``buffer`` alive: the caller holds it for as long as the view is used.
    """
    global _contents
    objc = (_runtime or _load())[0]
    if not isinstance(buffer, objc.objc_object):
        return buffer.contents().as_buffer(nbytes)
    if _contents is None:
        lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        lib.sel_registerName.restype = ctypes.c_void_p
        lib.sel_registerName.argtypes = [ctypes.c_char_p]
        pointer = ctypes.c_void_p
        send = ("objc_msgSend", lib)
        _contents = (
            ctypes.CFUNCTYPE(pointer, pointer, pointer)(send),
            lib.sel_registerName(b"contents"),
            ctypes.CFUNCTYPE(ctypes.c_size_t, pointer, pointer)(send),
            lib.sel_registerName(b"length"),
        )
    read, selector, measure, length = _contents
    identity = objc.pyobjc_id(buffer)
    available = measure(identity, length)
    if nbytes > available:
        # The bridge bounded its view by nothing at all; a raw pointer must be bounded here.
        raise ValueError(f"cannot view {nbytes} bytes of a {available}-byte Metal buffer")
    address = read(identity, selector)
    if not address:
        raise ValueError("Metal buffer has no CPU-visible contents (private storage)")
    return memoryview((ctypes.c_char * nbytes).from_address(address)).cast("B")


_object_senders = {}


def _object_send(selector, arguments):
    """``objc_msgSend`` for a selector whose arguments are all object or pointer sized."""
    key = (selector, arguments)
    found = _object_senders.get(key)
    if found is None:
        lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        lib.sel_registerName.restype = ctypes.c_void_p
        lib.sel_registerName.argtypes = [ctypes.c_char_p]
        pointer = ctypes.c_void_p
        prototype = ctypes.CFUNCTYPE(pointer, pointer, pointer, *([pointer] * arguments))
        found = _object_senders[key] = (prototype(("objc_msgSend", lib)), lib.sel_registerName(selector))
    return found


def _new(target, selector, *arguments):
    """Send a ``new`` selector taking Objective-C objects; the proxy returned is the sole owner."""
    objc, release = (_runtime or _load())[:2]
    if not isinstance(target, objc.objc_object):
        return getattr(target, selector.decode().replace(":", "_"))(*arguments)
    send, name = _object_send(selector, len(arguments))
    # ``arguments`` keeps every proxy alive across the call.
    return _adopt(objc, release, send(objc.pyobjc_id(target), name, *[objc.pyobjc_id(a) for a in arguments]))


def _new_with_error(target, selector, argument):
    """Send ``new...:error:``; returns ``(object or None, NSError or None)`` as the bridge does."""
    objc, release = (_runtime or _load())[:2]
    if not isinstance(target, objc.objc_object):
        return getattr(target, selector.decode().replace(":", "_"))(argument, None)
    send, name = _object_send(selector, 2)
    failure = ctypes.c_void_p()
    # The error comes back autoreleased: take the proxy's reference before the pool drains.
    with objc.autorelease_pool():
        created = _adopt(
            objc, release, send(objc.pyobjc_id(target), name, objc.pyobjc_id(argument), ctypes.addressof(failure))
        )
        error = objc.objc_object(c_void_p=failure) if failure.value else None
    return created, error


def command_queue(device):
    """``newCommandQueue``."""
    return _new(device, b"newCommandQueue")


def library_with_url(device, url):
    """``newLibraryWithURL:error:``."""
    return _new_with_error(device, b"newLibraryWithURL:error:", url)


def function_with_name(library, name):
    """``newFunctionWithName:``; ``None`` when the library has no such function."""
    objc = (_runtime or _load())[0]
    if not isinstance(library, objc.objc_object):
        return library.newFunctionWithName_(name)
    import Foundation

    # A Python str crosses the bridge as a new NSString; here it must be one already.
    return _new(library, b"newFunctionWithName:", Foundation.NSString.stringWithString_(name).nsstring())


def compute_pipeline_state(device, function):
    """``newComputePipelineStateWithFunction:error:``."""
    return _new_with_error(device, b"newComputePipelineStateWithFunction:error:", function)


def binary_archive(device, descriptor):
    """``newBinaryArchiveWithDescriptor:error:``."""
    return _new_with_error(device, b"newBinaryArchiveWithDescriptor:error:", descriptor)
