"""
Task 1 — A* Story Plot Generator
=================================
Run: python task1_search/src/main.py
"""

import os
import sys
import subprocess
import webbrowser
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from event_graph import NarrativeGraph
from astar import astar_search
from visualize_html import build_html


def _pick(prompt, options, graph):
    print(f"\n{'─'*60}\n{prompt}\n{'─'*60}")
    for i, nid in enumerate(options, 1):
        print(f"  {i:2}. {graph.get_label(nid)}")
    while True:
        try:
            c = int(input(f"\nEnter choice (1-{len(options)}): "))
            if 1 <= c <= len(options):
                return options[c - 1]
        except (ValueError, EOFError):
            pass
        print("  Invalid, try again.")


def _open_in_browser(path_str: str) -> None:
    p = Path(path_str).resolve()
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(p)], check=False)
        else:
            subprocess.run(["xdg-open", str(p)], check=False)
    except Exception:
        webbrowser.open_new_tab(p.as_uri())


def main():
    print("=" * 60)
    print("  A* STORY PLOT GENERATOR — Hero's Journey")
    print("=" * 60)

    graph = NarrativeGraph()
    print(f"\n  {len(graph.get_all_node_ids())} story events loaded.")

    start = _pick("Choose your STARTING character:", graph.get_start_nodes(), graph)
    goal  = _pick("Choose your ENDING event:",       graph.get_goal_nodes(),  graph)

    print(f"\n  Running A* ...\n  Start : {graph.get_label(start)}\n  Goal  : {graph.get_label(goal)}\n")

    result = astar_search(start, goal, graph.get_neighbors, graph.heuristic)

    if not result.success:
        print("[!] No path found."); sys.exit(1)

    act_names = {1: "ACT I — DEPARTURE", 2: "ACT II — INITIATION", 3: "ACT III — RETURN"}

    print("\n" + "=" * 60)
    print("  GENERATED STORY — HERO'S JOURNEY")
    print("=" * 60)

    current_act = None
    for i, nid in enumerate(result.path):
        act = graph.get_act(nid)
        if act != current_act:
            current_act = act
            print(f"\n  ── {act_names[act]} ──")
        stage_name = graph.get_stage_name(graph.get_stage(nid))
        print(f"  [{i+1:2}] {stage_name:30s}  {graph.get_label(nid)}")

    import textwrap
    print("\n" + "─" * 60)
    print("  FULL NARRATIVE")
    print("─" * 60)
    prose = graph.narrate_story(result.path)
    for line in textwrap.wrap(prose, width=56):
        print(f"  {line}")

    print("\n" + "=" * 60)
    print(f"  Total cost      : {result.total_cost:.1f}")
    print(f"  Story beats     : {len(result.path)}")
    print(f"  Nodes explored  : {len(result.explored_order)} / {len(graph.nodes)}")
    print(f"  Heuristic       : Act-distance (admissible)")
    print(f"  Optimal path    : Yes — A* guarantees lowest-cost solution")
    print("=" * 60)

    vis_dir   = os.path.join(os.path.dirname(__file__), "..", "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    html_path = os.path.abspath(os.path.join(vis_dir, "story_interactive.html"))

    build_html(graph, result, start=start, goal=goal, output_path=html_path)
    _open_in_browser(html_path)
    print(f"  Opened in browser: {html_path}")


if __name__ == "__main__":
    main()