
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler


project_folder = Path(__file__).resolve().parent.parent

logs_folder = project_folder / "logs"

logs_folder.mkdir(exist_ok=True)


def get_logger():

    logger = logging.getLogger("student_analytics")

    logger.setLevel(logging.INFO)

    logger.propagate = False

    if not logger.handlers:

        handler = RotatingFileHandler(
            logs_folder / "app.log",
            maxBytes=1000000,
            backupCount=3,
            encoding="utf-8"
        )

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s"
        )

        handler.setFormatter(formatter)

        logger.addHandler(handler)

    return logger


logger = get_logger()
