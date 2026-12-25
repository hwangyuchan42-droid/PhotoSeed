import threading
_context=threading.local()
def enable(flag):
    _context.quick=bool(flag)
def active():
    return getattr(_context,'quick',False)
