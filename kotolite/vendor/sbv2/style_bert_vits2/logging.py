try:
    from loguru import logger
    from style_bert_vits2.utils.stdout_wrapper import SAFE_STDOUT

    logger.remove()
    logger.add(
        SAFE_STDOUT,
        format="<g>{time:MM-DD HH:mm:ss}</g> |<lvl>{level:^8}</lvl>| {file}:{line} | {message}",
        backtrace=True,
        diagnose=True,
    )
except ImportError:
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logger = _logging.getLogger("kotolite.sbv2")
