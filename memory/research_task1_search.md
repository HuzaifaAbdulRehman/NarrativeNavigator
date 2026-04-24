---
name: A* Story Generation Research
description: Research findings for Task 1 - event graph design, heuristic, visualization approach, academic backing
type: reference
---

**Event Graph:** Based on Hero's Journey (Campbell, 12 stages) with branching sub-events per stage (~45 nodes total).

**Heuristic:** Act-counting heuristic — h(n) = remaining required story acts. Admissible because you must pass through at least that many acts. Edge weights: 1 for natural transitions, 3 for dramatic jumps.

**Visualization:** NetworkX + Matplotlib FuncAnimation. Color coding: gray=unexplored, yellow=frontier, blue=explored, red=final path. Reference: Medium article on Dijkstra's visualization with NetworkX.

**Academic backing:**
- GraphPlan (arXiv 2102.02977) - story generation by planning with event graph
- AAAI 2013 - Story Generation with Crowdsourced Plot Graphs (Georgia Tech)
- SCORE framework (arXiv 2503.23512) - narrative coherence scoring
- ACM survey on Automatic Story Generation (doi:10.1145/3453156)

**Sources:**
- https://arxiv.org/abs/2102.02977
- https://faculty.cc.gatech.edu/~riedl/pubs/aaai13.pdf
- https://networkx.org/documentation/stable/auto_examples/3d_drawing/plot_3d_animation_basic.html
- https://github.com/ankurankan/nx_animation
