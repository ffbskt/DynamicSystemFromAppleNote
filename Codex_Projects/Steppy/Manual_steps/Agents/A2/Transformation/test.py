from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.Test.g_space_wildcard_test import run_g_space_wildcard_test


if __name__ == "__main__":
    run_g_space_wildcard_test()
