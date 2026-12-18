"""Launcher: runs DepthSbS as a child process and always restores the mouse
pointer afterwards, even if the app crashes or is killed."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from depthsbs.winapi import restore_cursor_everywhere  # noqa: E402


def main():
    py = sys.executable
    args = [py, "-m", "depthsbs.main"] + sys.argv[1:]
    try:
        code = subprocess.call(args, cwd=HERE)
    finally:
        restore_cursor_everywhere()
    return code


if __name__ == "__main__":
    sys.exit(main())
