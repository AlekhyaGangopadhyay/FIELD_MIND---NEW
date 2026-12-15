"""Loopback industrial display for one observation or a snapshot of all mine nodes."""
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))

from mine_display import telemetry
from mine_display.server import DisplayHandler as BaseHandler, ThreadingHTTPServer, main

CATALOG = telemetry.CATALOG
REQUIRED = telemetry.INDUSTRIAL
make_frame = partial(telemetry.make_frame, required=REQUIRED)
snapshot = partial(telemetry.snapshot, required=REQUIRED)


class DisplayHandler(BaseHandler):
    directory = HERE
    required = REQUIRED
    allow_commands = False


if __name__ == "__main__":
    main(DisplayHandler)
