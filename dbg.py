from loguru import logger

def d(msg=None, **kwargs):
    if msg:
        logger.info(f"{msg}")
    for name, value in kwargs.items():
        logger.info(f"{name}: {value}")