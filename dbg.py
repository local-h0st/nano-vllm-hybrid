import inspect

from loguru import logger

_VERSION = 0

def d(msg=None, **kwargs):
    frame = inspect.currentframe()
    caller_frame = frame.f_back if frame else None
    caller_name = caller_frame.f_code.co_name if caller_frame else None

    s = ""
    for name, value in kwargs.items():
        s += f"{name}: {value}, \t"

    logger.info(f"in {caller_name}(): {msg}\n{s}")