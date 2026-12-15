import inspect

from loguru import logger
_VERSION = 1
_USE_MIXED_SCHEDULE = True
_BANNED_PREFIX_CACHE = True

def d(msg="", **kwargs):
    frame = inspect.currentframe()
    caller_frame = frame.f_back if frame else None
    caller_name = caller_frame.f_code.co_name if caller_frame else None

    s = ""
    for name, value in kwargs.items():
        if name[-3:] == "__n":
            s += f"{name}:\n{value}, \n"
        else:
            s += f"{name}: {value}, \n"

    logger.info(f"\nin {caller_name}(): {msg}\n{s}")