from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.request
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.agent import BASE_DIR, glue_same_nodes
from model import Model, visualize_glued_graph
from utils import G_SPACE_PATH, load_graph


DEFAULT_IMAGE_PATH = BASE_DIR / "glued_graph.png"
DEFAULT_MODEL = "gemma3:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def build_glued_graph():
    #   TODO Use transformation
    pass

def compact_graph_text(G, max_edges: int = 40) -> str:
    lines = ["Nodes:"]
    for node, data in sorted(G.nodes(data=True)):
        lines.append(
            f"- {node}: type={data.get('type')} label={data.get('label')} "
            f"count={data.get('count')}"
        )

    lines.append("\nEdges, sorted by weight:")
    edges = sorted(G.edges(data=True), key=lambda item: -item[2].get("weight", 0))
    for source, target, data in edges[:max_edges]:
        loop = " loop" if source == target else ""
        lines.append(
            f"- {source} -> {target}{loop}: weight={data.get('weight')} "
            f"type_counts={dict(data.get('type_counts', {}))} "
            f"role_counts={dict(data.get('role_counts', {}))}"
        )
    return "\n".join(lines)


def image_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def ask_ollama(model: str, image_path: Path, graph_text=None: str) -> str:
    prompt = (
        "You are looking at a directed glued graph visualization. "
        "Node color means node type; node labels show type:label, id, and count. "
        "Edge labels/widths show repeated connection weights.\n\n"
        "Describe this graph clearly. Explain the main node types, the largest "
        "nodes, and which nodes connect to which. Mention the strongest weighted "
        "connections and any loops if visible.\n\n"
        "Use this exact graph data to avoid guessing:\n"
        f"{graph_text}"
    )
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 900},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_to_base64(image_path)],
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Ollama to describe A2 glued graph image.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "glued_graph_description.md")
    args = parser.parse_args()

    glued = build_glued_graph()
    if not args.image.exists():
        visualize_glued_graph(glued, args.image)

    # graph_text = compact_graph_text(glued)
    answer = ask_ollama(args.model, args.image)
    args.output.write_text(answer + "\n", encoding="utf-8")
    print(answer)
    print(f"\nsaved description: {args.output}")


if __name__ == "__main__":
    main()
