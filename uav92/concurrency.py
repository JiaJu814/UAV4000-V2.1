"""Shared cap for Windows schedulers. Keep CPU libraries single threaded."""
DEFAULT_WORKERS = 12
MAX_WORKERS = 18


def add_limit(parser):
    parser.add_argument("--limit", "--workers", dest="workers", type=int,
                        choices=range(1, MAX_WORKERS + 1), default=DEFAULT_WORKERS,
                        help="Concurrent jobs (1-18, default: %(default)s)")
