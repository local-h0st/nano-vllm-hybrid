import inspect

from loguru import logger

import datetime

now_str = datetime.datetime.now().strftime("%y%m%d-%H%M")

ENABLE_PROFILER = True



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