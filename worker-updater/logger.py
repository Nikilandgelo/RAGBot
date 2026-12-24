import os
from logging import getLogger, DEBUG, INFO, FileHandler, Formatter, Logger


def setup_logger(name: str) -> Logger:
    logger = getLogger(name)
    logger.propagate = False
    if logger.hasHandlers():
        return logger

    logger.setLevel(level=DEBUG if os.environ["DEBUG"] else INFO)
    handler = FileHandler(filename=f"worker-updater/logs/{name}.log", mode="w", encoding="utf-8")
    handler.setFormatter(
        fmt=Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(hdlr=handler)
    return logger
