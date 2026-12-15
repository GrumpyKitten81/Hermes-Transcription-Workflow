"""Private supervisor entrypoint; resolve process inputs at startup."""

import sys
from pathlib import Path

from audioanalysis.application.jobs import run_worker
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings, load_environment


def main():
    load_environment()
    run_worker(Path(sys.argv[1]), settings=capture_settings(), services=build_services())


if __name__ == "__main__":
    main()
