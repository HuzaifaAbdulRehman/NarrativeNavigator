"""
Narrative Event Graph — Loader & Heuristic
===========================================
Loads the Hero's Journey event graph from JSON and provides the
neighbor function and admissible heuristic required by astar.py.
"""

import json
import os
from typing import Dict, List, Optional, Tuple


class NarrativeGraph:
    """
    Represents the Hero's Journey event graph.

    Nodes are story beats (e.g. 'ordinary_farmer', 'ordeal_battle').
    Each node has a stage (1-12), an act (1-3), and a human-readable label.
    Edges are directed and carry a narrative-coherence weight.
    """

    # Number of acts in the Hero's Journey structure
    TOTAL_ACTS = 3

    def __init__(self, json_path: Optional[str] = None):
        if json_path is None:
            json_path = os.path.join(
                os.path.dirname(__file__), "..", "data", "event_graph.json"
            )
        self._load(json_path)

    def _load(self, json_path: str) -> None:
        with open(json_path, "r") as f:
            data = json.load(f)

        self.nodes: Dict[str, dict] = data["nodes"]
        self.metadata: dict = data.get("metadata", {})

        # Build adjacency list: node_id -> [(neighbor_id, weight), ...]
        self.adj: Dict[str, List[Tuple[str, float]]] = {nid: [] for nid in self.nodes}
        for edge in data["edges"]:
            src, dst, w = edge["from"], edge["to"], edge["weight"]
            self.adj[src].append((dst, float(w)))

    def get_neighbors(self, node_id: str) -> List[Tuple[str, float]]:
        """Return list of (neighbor_id, edge_cost) for a given node."""
        return self.adj.get(node_id, [])

    def heuristic(self, node_id: str, goal_id: str) -> float:
        """
        Admissible narrative-coherence heuristic.

        Estimates cost as the number of act transitions still required
        to reach the goal's act from the current node's act. Since every
        act transition costs at least 1 (minimum edge weight), this
        never overestimates and is therefore admissible.

        h(n) = max(0, goal_act - current_act)
        """
        current_act = self.nodes[node_id]["act"]
        goal_act = self.nodes[goal_id]["act"]
        return float(max(0, goal_act - current_act))

    def get_label(self, node_id: str) -> str:
        """Return the human-readable narrative label for a node."""
        return self.nodes[node_id]["label"]

    def get_act(self, node_id: str) -> int:
        return self.nodes[node_id]["act"]

    def get_stage(self, node_id: str) -> int:
        return self.nodes[node_id]["stage"]

    def get_start_nodes(self) -> List[str]:
        """Return all nodes in Stage 1 (Ordinary World)."""
        return [nid for nid, info in self.nodes.items() if info["stage"] == 1]

    def get_goal_nodes(self) -> List[str]:
        """Return all nodes in Stage 12 (Return with the Elixir)."""
        return [nid for nid, info in self.nodes.items() if info["stage"] == 12]

    def get_all_node_ids(self) -> List[str]:
        return list(self.nodes.keys())

    def get_stage_name(self, stage: int) -> str:
        """Return the Hero's Journey stage name."""
        stage_names = {
            1: "Ordinary World",
            2: "Call to Adventure",
            3: "Refusal of the Call",
            4: "Meeting the Mentor",
            5: "Crossing the Threshold",
            6: "Tests, Allies & Enemies",
            7: "Approach",
            8: "The Ordeal",
            9: "The Reward",
            10: "The Road Back",
            11: "Resurrection",
            12: "Return with the Elixir",
        }
        return stage_names.get(stage, f"Stage {stage}")

    # Full narrative sentence for each node — reads as natural story prose
    _NARRATIVE = {
        # Ordinary World — each character gets a distinct voice
        "ordinary_farmer":   "Once, a young farmer tended the land from dawn to dusk, living quietly, expecting nothing more from life than the next harvest.",
        "ordinary_student":  "Once, a curious student spent long nights buried in ancient texts, convinced that the answers to life's great questions were hidden somewhere in the words.",
        "ordinary_soldier":  "Once, a retired soldier lived alone on the edge of town, haunted by the wars behind and grateful, at least, for the silence.",
        "ordinary_orphan":   "Once, a young orphan survived day to day by wit alone — stealing bread, sleeping in doorways, trusting no one.",
        "ordinary_merchant": "Once, a traveling merchant moved from town to town, always striking a deal, always moving on, never calling any place home.",
        "ordinary_princess": "Once, a sheltered princess gazed out from her tower each morning, watching the world pass below, wondering if it would ever include her.",
        "ordinary_thief":    "Once, a cunning thief lived by the shadows, planning one last job — after which, the plan was simple: disappear for good and never look back.",
        "ordinary_healer":   "Once, a village healer rose before sunrise each morning to tend the sick, finding purpose in small acts of care and asking for nothing in return.",
        # Call to Adventure — these must feel like a disruption to the ordinary world
        "call_letter":    "That ordinary life ended the day a mysterious letter arrived — sealed with an unfamiliar mark, carrying a warning that could not be ignored.",
        "call_stranger":  "Everything changed when a wounded stranger collapsed at the door, barely breathing, clutching a message that was clearly meant to be delivered.",
        "call_disaster":  "Then, without warning, disaster tore through the world — fire, chaos, loss — and nothing would ever be the same again.",
        "call_vision":    "Then came the vision — vivid and unavoidable — a haunting glimpse of a hidden truth that no amount of sleep could wash away.",
        # Refusal — must read as a genuine internal conflict, not just stubbornness
        "refusal_fear":   "The call was real, but so was the fear. Who was this person to answer it? Surely someone more capable, more prepared, more worthy — anyone else.",
        "refusal_duty":   "And yet the hero could not simply walk away. People here depended on this one person. Leaving felt like abandonment, like choosing adventure over responsibility.",
        # Mentor — must feel like the turning point that resolves the refusal
        "mentor_elder":   "It was an old and weathered figure who finally broke through the doubt — someone who had carried this knowledge for decades, waiting for the right moment to pass it on.",
        "mentor_friend":  "Then an unexpected face appeared: an old friend, long absent, who returned at exactly the right moment carrying hard-won skills and a quiet certainty about what needed to be done.",
        "mentor_spirit":  "That night, a spirit appeared in a dream — calm and clear — and spoke words that cut through every excuse: the path had already been chosen, and the only question was whether to walk it.",
        # Threshold — departure must feel earned, not sudden
        "threshold_leave":  "And so, with fear still present but no longer in charge, the hero left — stepping past the last familiar boundary and into the unknown.",
        "threshold_portal": "The portal appeared as if waiting — a shimmering tear in the air that led somewhere no map had ever marked — and the hero walked through it.",
        "threshold_ship":   "At dawn, the hero boarded the ship. As the coast disappeared behind, the old life became a memory and the journey became real.",
        # Tests — each must read as a distinct challenge encountered along the way
        "test_companion":  "Not far down the road, a stranger emerged from the shadows — someone who had been following — and when the moment came to trust, the hero did.",
        "test_betrayal":   "Then came the betrayal — from someone trusted, someone close — and the wound it left behind was deeper than any blade.",
        "test_ambush":     "Without warning, enemies closed in from every side — and in the chaos that followed, the hero discovered a resilience that had never been tested before.",
        "test_riddle":     "Progress halted at a riddle with no obvious answer, and the only way through was to think clearly when every instinct said to run.",
        # Approach — closing in on the source of the conflict
        "approach_fortress":  "At last the enemy's fortress came into view — massive, cold, and built to intimidate — and for the first time the scale of what lay ahead was truly clear.",
        "approach_weakness":  "But careful observation revealed what brute force never would: a weakness, a crack in the enemy's design, small enough to miss and large enough to matter.",
        "approach_disguise":  "The only way in was to become someone else entirely — and so the hero did, slipping through the enemy's own gates wearing a borrowed face.",
        # Ordeal — the darkest, most difficult moment of the story
        "ordeal_battle":    "And then the battle came — not the kind that could be avoided or negotiated — a full reckoning against the dark force that had been the source of everything.",
        "ordeal_capture":   "The hero was taken. Imprisoned, stripped of every advantage, facing what seemed like the end — and all that remained was the refusal to give up.",
        "ordeal_sacrifice": "To go further, something precious had to be given up — and the hero gave it, knowing the cost, choosing the mission over the comfort of keeping it.",
        "ordeal_inner":     "The hardest battle was not against an enemy but against the hero's own inner demons — every doubt, every failure, every moment of shame — faced at last and not flinched from.",
        # Reward — the result of surviving the ordeal
        "reward_power":     "Something had shifted in the ordeal. The hero emerged with a capability never possessed before — earned, not given, and unmistakably real.",
        "reward_treasure":  "The treasure was everything it was said to be — and holding it, the hero understood for the first time that the journey itself had been the greater prize.",
        "reward_knowledge": "What the hero gained was not a weapon or a relic but understanding — a clarity about the truth of things that changed how every next step would be taken.",
        "reward_respect":   "The enemies who had once stood against the hero lowered their weapons. Respect had been earned in the hardest possible way, and it changed the shape of the world.",
        # Road Back — the journey home is not safe
        "road_chase":   "But the victory had not gone unnoticed. Enemies gave chase, and the road home became as dangerous as the road there had been.",
        "road_time":    "There was no time to rest. A race had begun against a clock no one could see, and arriving too late meant all of it had been for nothing.",
        "road_doubt":   "Somewhere on the road back, the certainty faded. Doubt crept in — quiet and persistent — asking whether any of it had been worth the cost.",
        # Resurrection — the final test before returning
        "resurrection_final":   "One last confrontation stood between the hero and home — the kind that could not be talked around or delayed — and the hero walked into it.",
        "resurrection_escape":  "The hero nearly did not make it. But in that near-death moment, something broke open and reformed — and the person who escaped was not quite the same one who had been caught.",
        "resurrection_choice":  "The final test was not a battle but a decision: power on one side, love on the other — and only one could be chosen.",
        # Return — the story's resolution
        "return_home":        "And so the hero came home. The same streets, the same faces — but seen now through entirely different eyes.",
        "return_sacrifice":   "The hero did not come home. In the end, that life was given so that others could live — and in doing so, the hero became the reason those others made it back at all.",
        "return_new_world":   "There was no going back to what had been. Instead, from the wreckage, something new was built — and the hero had made it possible.",
        "return_wanderer":    "Home was no longer a place. The journey had made the hero restless in the best way, and so the road continued — toward the next horizon.",
        "return_throne":      "The people needed someone to lead, and the hero — who had once fled from responsibility — stepped forward at last and accepted it.",
        "return_reunion":     "At the end of all of it, the people left behind were waiting. That reunion — simple, quiet, full — made every mile of the road worth walking.",
        "return_bittersweet": "Peace came, eventually. But the cost of it sat heavy, and joy and grief arrived together, as they often do when something real has been won.",
        "return_legend":      "Years passed. The hero's name outlasted the age — told in stories, whispered in hard times, carried forward by people who needed to believe such things were possible.",
    }

    # Node-pair bridges: inserted BETWEEN two specific adjacent nodes.
    # Key = (from_node, to_node). Explains the causal link between the two beats.
    _BRIDGES = {
        # Refusal → Mentor: something had to push them past the refusal
        ("refusal_fear",  "mentor_elder"):  "But doubt alone is not a permanent answer.",
        ("refusal_fear",  "mentor_friend"): "But doubt alone is not a permanent answer.",
        ("refusal_fear",  "mentor_spirit"): "But doubt alone is not a permanent answer.",
        ("refusal_duty",  "mentor_elder"):  "It was not a choice made lightly — but in the end, staying was no longer possible either.",
        ("refusal_duty",  "mentor_friend"): "It was not a choice made lightly — but in the end, staying was no longer possible either.",
        ("refusal_duty",  "mentor_spirit"): "It was not a choice made lightly — but in the end, staying was no longer possible either.",
        # Mentor → Threshold: the mentor gave them what they needed to actually leave
        ("mentor_elder",  "threshold_leave"): "With that knowledge finally in hand, hesitation gave way to resolve.",
        ("mentor_elder",  "threshold_ship"):  "With that knowledge finally in hand, hesitation gave way to resolve.",
        ("mentor_elder",  "threshold_portal"):"With that knowledge finally in hand, hesitation gave way to resolve.",
        ("mentor_friend", "threshold_leave"): "Together, the two set out — the friend's return had made the impossible feel merely difficult.",
        ("mentor_friend", "threshold_ship"):  "Together, the two set out — the friend's return had made the impossible feel merely difficult.",
        ("mentor_friend", "threshold_portal"):"Together, the two set out — the friend's return had made the impossible feel merely difficult.",
        ("mentor_spirit", "threshold_leave"): "The dream left no room for further delay.",
        ("mentor_spirit", "threshold_ship"):  "The dream left no room for further delay.",
        ("mentor_spirit", "threshold_portal"):"The dream left no room for further delay.",
        # Tests → Approach: the tests happened on the way to the destination
        ("test_ambush",   "approach_fortress"): "The attack had come because the hero was getting close — and now it was clear why.",
        ("test_ambush",   "approach_weakness"): "The attack had come because the hero was getting close — and the fight had taught something useful.",
        ("test_betrayal", "approach_disguise"): "The betrayal had shown exactly how the enemy thought — and that knowledge became the disguise.",
        ("test_riddle",   "approach_weakness"): "Solving the riddle had sharpened the hero's thinking, and that same sharpness now revealed something the enemy had tried to hide.",
        # Ordeal → Reward: the reward is a direct consequence of surviving the ordeal
        ("ordeal_inner",    "reward_knowledge"): "Facing the self had taught the hero more than any enemy ever could.",
        ("ordeal_capture",  "reward_knowledge"): "In captivity, stripped of everything else, the hero had nothing to do but think — and thinking had revealed everything.",
        ("ordeal_sacrifice","reward_knowledge"): "The sacrifice had purchased something priceless in return.",
        ("ordeal_battle",   "reward_power"):     "The battle had broken the hero open and rebuilt something stronger in its place.",
    }

    def narrate_story(self, path: List[str]) -> str:
        """Return the story as flowing narrative prose with causal bridges between beats."""
        sentences = []
        for i, nid in enumerate(path):
            # Insert bridge BEFORE this node if there's one for the previous→current pair
            if i > 0:
                bridge = self._BRIDGES.get((path[i - 1], nid), "")
                if bridge:
                    sentences.append(bridge)
            sentence = self._NARRATIVE.get(nid)
            if sentence:
                sentences.append(sentence)
        return " ".join(sentences)

    # Narrative connectors: maps (from_stage, to_stage) → transition phrase
    _CONNECTORS = {
        (1, 2): "But that quiet life was not to last.",
        (2, 3): "Yet the hero hesitated.",
        (3, 4): "Then, at the lowest moment,",
        (4, 5): "Armed with new purpose,",
        (5, 6): "The journey beyond was not easy.",
        (6, 7): "Still, the hero pressed on.",
        (7, 8): "And then came the moment of truth.",
        (8, 9): "Against all odds,",
        (9, 10): "But the victory brought new danger.",
        (10, 11): "In the darkest hour,",
        (11, 12): "And so, forever changed,",
    }

    def get_narrative_connector(self, from_node: str, to_node: str) -> str:
        """Return a bridging sentence between two story beats."""
        s1 = self.get_stage(from_node)
        s2 = self.get_stage(to_node)
        return self._CONNECTORS.get((s1, s2), "")

    def print_path_as_story(self, path: List[str]) -> str:
        """Convert a list of node IDs into a readable narrative."""
        lines = []
        for i, node_id in enumerate(path):
            stage = self.get_stage(node_id)
            stage_name = self.get_stage_name(stage)
            label = self.get_label(node_id)
            lines.append(f"  [{stage_name}] {label}")
        return "\n".join(lines)
