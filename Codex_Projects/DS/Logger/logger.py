"""Small JSON-friendly logger used by graph transformation code."""

import json
import logging


class JSONLogger:
    """Log structured events without requiring an external logging package."""

    def __init__(self, name="DS", level=logging.WARNING):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
            self.logger.addHandler(handler)

    def _serialize(self, value):
        try:
            json.dumps(value)
            return value
        except TypeError:
            return repr(value)

    def _log(self, level, message=None, **kwargs):
        payload = {key: self._serialize(value) for key, value in kwargs.items()}
        if payload:
            self.logger.log(level, "%s %s", message, json.dumps(payload, sort_keys=True))
        else:
            self.logger.log(level, "%s", message)

    def debug(self, message=None, **kwargs):
        self._log(logging.DEBUG, message, **kwargs)

    def info(self, message=None, **kwargs):
        self._log(logging.INFO, message, **kwargs)

    def error(self, message=None, **kwargs):
        self._log(logging.ERROR, message, **kwargs)
