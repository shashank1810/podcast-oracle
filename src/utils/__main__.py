"""
Entry point for `python -m src.utils.healthcheck`.

Python's -m flag requires a __main__.py in the package, OR for the
module itself to have an `if __name__ == "__main__"` block. We use
this file so the command `python -m src.utils.healthcheck` dispatches
to healthcheck.main() cleanly.
"""

from src.utils.healthcheck import main

main()
