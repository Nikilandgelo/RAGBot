from logging import getLogger, StreamHandler, Formatter, DEBUG, INFO, Logger
from ragbot.settings import settings


def setup_logger(logger_name: str) -> Logger:
    logger = getLogger(logger_name)
    logger.propagate = False
    if logger.hasHandlers():
        return logger

    logger.setLevel(DEBUG if settings.DEBUG else INFO)

    handler = StreamHandler()
    formatter = Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

rag_logger = setup_logger("RagBot")
