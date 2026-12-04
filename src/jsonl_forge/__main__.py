"""Allow ``python -m jsonl_forge``."""

import sys

from .cli import main

sys.exit(main())
