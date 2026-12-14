"""Shared cap for Windows schedulers. Keep CPU libraries single threaded."""
MAX_WORKERS = 18


def add_limit(parser):
    parser.add_argument("--limit", "--workers", dest="workers", type=int,
                        choices=range(1, MAX_WORKERS + 1), default=MAX_WORKERS)
