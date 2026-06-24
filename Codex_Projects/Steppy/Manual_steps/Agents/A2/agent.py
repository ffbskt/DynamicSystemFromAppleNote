from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Any

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from model import Model, visualize_glued_graph
from utils import G_SPACE_PATH, load_graph


BASE_DIR = Path(__file__).resolve().parent



if __name__ == "__main__":
    pass