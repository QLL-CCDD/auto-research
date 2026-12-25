#!/usr/bin/env python3
"""Exact EFG tree representation, Exact EFCE/EFCCE/NFCCE Evaluator,
Full-Tree Farina (2021) Alg. 4 Fixed-Point Solver, and
AR106-05 Theorem 1 Path-Local O(D*A) Scale-Invariant Fixed-Point Solver.

All computations in this exact verification module use strict float64.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyspiel


# ---------------------------------------------------------------------------
# Stationary distribution solver for small column-stochastic matrices (float64)
# ---------------------------------------------------------------------------

def solve_column_stochastic_stationary(
    W: np.ndarray,
    delta_erg: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Solve W @ b = b, b >= 0, sum(b) = 1 for a small column-stochastic matrix W (m x m).

    Supports reducible / periodic matrices cleanly via closed communicating class
    decomposition (Tarjan SCC) when delta_erg == 0.0, or ergodic damping
    W_erg = (1 - delta_erg) * W + (delta_erg / m) * 11^T when delta_erg > 0.

    Returns:
        b: float64 vector of shape (m,) summing to 1 with b >= 0.
        residual: ||W @ b - b||_1 against the ORIGINAL (undamped) matrix W.
    """
    W = np.asarray(W, dtype=np.float64)
    m = W.shape[0]
    if m == 1:
        return np.array([1.0], dtype=np.float64), 0.0

    # Ensure numerical non-negativity and exact column stochasticity in working copy
    W_use = W.copy()
    if delta_erg > 0.0:
        W_use = (1.0 - delta_erg) * W_use + (delta_erg / float(m)) * np.ones((m, m), dtype=np.float64)
        # Ergodic positive matrix -> unique strictly positive stationary vector
        A = W_use - np.eye(m, dtype=np.float64)
        # Replace last row with sum(b) = 1
        A_sys = np.vstack([A[:-1, :], np.ones((1, m), dtype=np.float64)])
        rhs = np.zeros(m, dtype=np.float64)
        rhs[-1] = 1.0
        try:
            b = np.linalg.solve(A_sys, rhs)
        except np.linalg.LinAlgError:
            b, *_ = np.linalg.lstsq(A_sys, rhs, rcond=None)
        b = np.maximum(b, 0.0)
        s = float(b.sum())
        if s <= 0.0 or not np.isfinite(s):
            b = np.full(m, 1.0 / m, dtype=np.float64)
        else:
            b /= s
        res = float(np.sum(np.abs(W @ b - b)))
        return b, res

    # Exact closed-class decomposition (delta_erg == 0.0)
    # Edge c -> r exists iff W[r, c] > eps (column c transitions to row r).
    eps_edge = 1e-15
    adj = [[r for r in range(m) if W_use[r, c] > eps_edge] for c in range(m)]

    # Tarjan's SCC algorithm
    index_counter = [0]
    stack: List[int] = []
    on_stack = [False] * m
    indices = [-1] * m
    lowlink = [0] * m
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack[w]:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for v in range(m):
        if indices[v] == -1:
            strongconnect(v)

    # Identify closed (recurrent) SCCs: no outgoing edge leaves the component
    closed_sccs: List[List[int]] = []
    for comp in sccs:
        comp_set = set(comp)
        is_closed = True
        for c in comp:
            for r in adj[c]:
                if r not in comp_set:
                    is_closed = False
                    break
            if not is_closed:
                break
        if is_closed:
            closed_sccs.append(comp)

    if not closed_sccs:
        # Fallback to SVD nullspace
        _, _, vt = np.linalg.svd(W_use - np.eye(m, dtype=np.float64))
        b = np.abs(vt[-1])
        b /= max(float(b.sum()), 1e-30)
        return b, float(np.sum(np.abs(W @ b - b)))

    # Canonical deterministic mixture: equal weight across closed classes
    # (note: deterministic ordering ensures full-tree and path-local solvers
    # pick the EXACT same canonical element of ker(W - I) intersect Delta(m)
    # even when ker(W - I) has dimension > 1!)
    closed_sccs.sort(key=lambda comp: comp[0])
    b_total = np.zeros(m, dtype=np.float64)
    w_comp = 1.0 / float(len(closed_sccs))
    for comp in closed_sccs:
        k = len(comp)
        if k == 1:
            b_total[comp[0]] += w_comp
            continue
        sub_W = W_use[np.ix_(comp, comp)]
        # Re-normalize columns of closed submatrix to sum to 1 exactly
        col_sums = sub_W.sum(axis=0)
        col_sums = np.where(col_sums > 0.0, col_sums, 1.0)
        sub_W = sub_W / col_sums[None, :]
        A = sub_W - np.eye(k, dtype=np.float64)
        # Use row with largest norm dropped, replace with sum = 1
        row_norms = np.linalg.norm(A, axis=1)
        drop_row = int(np.argmin(row_norms))
        keep_rows = [i for i in range(k) if i != drop_row]
        A_sys = np.vstack([A[keep_rows, :], np.ones((1, k), dtype=np.float64)])
        rhs = np.zeros(k, dtype=np.float64)
        rhs[-1] = 1.0
        try:
            sub_b = np.linalg.solve(A_sys, rhs)
        except np.linalg.LinAlgError:
            sub_b, *_ = np.linalg.lstsq(A_sys, rhs, rcond=None)
        sub_b = np.maximum(sub_b, 0.0)
        s = float(sub_b.sum())
        if s <= 0.0 or not np.isfinite(s):
            sub_b = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            sub_b /= s
        for idx_local, idx_global in enumerate(comp):
            b_total[idx_global] += w_comp * sub_b[idx_local]

    b_total = np.maximum(b_total, 0.0)
    b_total /= float(b_total.sum())
    res = float(np.sum(np.abs(W @ b_total - b_total)))
    return b_total, res


# ---------------------------------------------------------------------------
# Exact Game Tree Representation (supports OpenSpiel & custom Python games)
# ---------------------------------------------------------------------------

@dataclass
class InfosetData:
    idx: int
    player: int
    key: str
    legal_actions: List[int]
    parent_seq: int  # -1 for root infoset of this player, else seq_id in [0, num_seqs)
    depth: int  # number of prior decisions of this player on path (0 for root)
    ancestor_infosets: List[int]  # [I_0, ..., I_{d-1}]
    ancestor_actions: List[int]  # [a_0_local_idx, ..., a_{d-1}_local_idx]
    seq_ids: List[int]  # sequence id for each local action index
    child_infosets_by_action: List[List[int]] = field(default_factory=list)
    histories: List[int] = field(default_factory=list)


@dataclass
class HistoryNode:
    node_id: int
    node_type: int  # 0=terminal, 1=chance, 2=decision
    player: int  # -1 terminal, -2 chance, >=0 player
    infoset_idx: int  # -1 if not decision
    chance_probs: Optional[List[float]] = None
    children: Optional[List[int]] = None  # indexed by local action or chance outcome
    returns: Optional[List[float]] = None  # terminal returns per player
    last_player_seq: Optional[List[int]] = None  # per-player last sequence id (-1 if none)


class ExactGameTree:
    """Flattened, indexed exact representation of a turn-based perfect-recall EFG."""

    def __init__(self, name: str, num_players: int, nodes: List[HistoryNode],
                 infosets_by_player: List[List[InfosetData]],
                 num_seqs_by_player: List[int],
                 seq_to_infoset_action: List[List[Tuple[int, int]]],
                 pyspiel_game: Optional[pyspiel.Game] = None):
        self.name = name
        self.num_players = num_players
        self.nodes = nodes
        self.infosets_by_player = infosets_by_player
        self.num_seqs_by_player = num_seqs_by_player
        self.seq_to_infoset_action = seq_to_infoset_action
        self.pyspiel_game = pyspiel_game

        # Precompute topological order (parent before child) for infosets of each player
        self.infoset_topo: List[List[int]] = []
        self.subtree_infosets: List[List[List[int]]] = []  # [p][I_root] -> all infosets I' >= I_root in topo order
        self.subtree_seqs_of_seq: List[List[List[int]]] = []  # [p][seq] -> seq and all descendant seqs under seq
        self.root_infosets: List[List[int]] = []

        for p in range(num_players):
            iset_list = infosets_by_player[p]
            n_isets = len(iset_list)
            # Sort by depth ascending -> valid top-down topological order
            topo = sorted(range(n_isets), key=lambda i: (iset_list[i].depth, i))
            self.infoset_topo.append(topo)
            self.root_infosets.append([i for i in topo if iset_list[i].parent_seq == -1])

            # Compute descendant infosets for each infoset I (including I itself)
            sub_isets: List[List[int]] = [[] for _ in range(n_isets)]
            for i in reversed(topo):
                desc = [i]
                for a_children in iset_list[i].child_infosets_by_action:
                    for c in a_children:
                        desc.extend(sub_isets[c])
                # Deduplicate preserving top-down order
                seen = set()
                ordered = []
                for x in desc:
                    if x not in seen:
                        seen.add(x)
                        ordered.append(x)
                ordered.sort(key=lambda idx: (iset_list[idx].depth, idx))
                sub_isets[i] = ordered
            self.subtree_infosets.append(sub_isets)

            # Compute descendant sequences for each sequence sigma = (I, a_local)
            n_seqs = num_seqs_by_player[p]
            sub_seqs: List[List[int]] = [[] for _ in range(n_seqs)]
            for s_id in range(n_seqs):
                i_idx, a_loc = seq_to_infoset_action[p][s_id]
                seqs_under = [s_id]
                for c in iset_list[i_idx].child_infosets_by_action[a_loc]:
                    for desc_i in sub_isets[c]:
                        seqs_under.extend(iset_list[desc_i].seq_ids)
                sub_seqs[s_id] = seqs_under
            self.subtree_seqs_of_seq.append(sub_seqs)

        # Compute max payoff magnitude U per player
        self.max_abs_utility = [0.0] * num_players
        self.min_utility = [float("inf")] * num_players
        self.max_utility = [float("-inf")] * num_players
        for node in nodes:
            if node.node_type == 0 and node.returns is not None:
                for p in range(num_players):
                    v = float(node.returns[p])
                    self.max_abs_utility[p] = max(self.max_abs_utility[p], abs(v))
                    self.min_utility[p] = min(self.min_utility[p], v)
                    self.max_utility[p] = max(self.max_utility[p], v)
        self.utility_range = [self.max_utility[p] - self.min_utility[p] for p in range(num_players)]

        # Map (infoset_key) -> (player, iset_idx)
        self.key_to_player_iset: Dict[str, Tuple[int, int]] = {}
        for p in range(num_players):
            for iset in infosets_by_player[p]:
                self.key_to_player_iset[iset.key] = (p, iset.idx)

    @classmethod
    def from_pyspiel_game(cls, game_name: str, game: Optional[pyspiel.Game] = None) -> "ExactGameTree":
        if game is None:
            game = pyspiel.load_game(game_name)
        if game.get_type().dynamics == pyspiel.GameType.Dynamics.SIMULTANEOUS:
            game = pyspiel.convert_to_turn_based(game)
        num_players = game.num_players()

        nodes: List[HistoryNode] = []
        infosets_by_player: List[List[InfosetData]] = [[] for _ in range(num_players)]
        key_to_idx: List[Dict[str, int]] = [{} for _ in range(num_players)]
        seq_to_infoset_action: List[List[Tuple[int, int]]] = [[] for _ in range(num_players)]

        def dfs(
            state: pyspiel.State,
            player_paths: List[List[Tuple[int, int, int]]],  # per player: [(iset_idx, a_loc, seq_id), ...]
        ) -> int:
            nid = len(nodes)
            if state.is_terminal():
                last_seq = [player_paths[p][-1][2] if player_paths[p] else -1 for p in range(num_players)]
                nodes.append(
                    HistoryNode(
                        node_id=nid,
                        node_type=0,
                        player=-1,
                        infoset_idx=-1,
                        returns=[float(r) for r in state.returns()],
                        last_player_seq=last_seq,
                    )
                )
                return nid

            if state.is_chance_node():
                outcomes = state.chance_outcomes()
                probs = [float(pr) for _, pr in outcomes]
                node = HistoryNode(
                    node_id=nid,
                    node_type=1,
                    player=-2,
                    infoset_idx=-1,
                    chance_probs=probs,
                    children=[],
                )
                nodes.append(node)
                ch_ids = []
                for act, _ in outcomes:
                    nxt = state.child(act)
                    ch_ids.append(dfs(nxt, player_paths))
                node.children = ch_ids
                return nid

            p = state.current_player()
            assert 0 <= p < num_players
            key = state.information_state_string(p)
            legal = list(state.legal_actions())
            path_p = player_paths[p]
            parent_seq = path_p[-1][2] if path_p else -1
            anc_isets = [t[0] for t in path_p]
            anc_acts = [t[1] for t in path_p]

            if key not in key_to_idx[p]:
                i_idx = len(infosets_by_player[p])
                key_to_idx[p][key] = i_idx
                seq_ids = []
                for a_loc in range(len(legal)):
                    s_id = len(seq_to_infoset_action[p])
                    seq_to_infoset_action[p].append((i_idx, a_loc))
                    seq_ids.append(s_id)
                iset = InfosetData(
                    idx=i_idx,
                    player=p,
                    key=key,
                    legal_actions=legal,
                    parent_seq=parent_seq,
                    depth=len(path_p),
                    ancestor_infosets=anc_isets,
                    ancestor_actions=anc_acts,
                    seq_ids=seq_ids,
                    child_infosets_by_action=[[] for _ in legal],
                    histories=[],
                )
                infosets_by_player[p].append(iset)
                # Link parent infoset -> this child infoset
                if parent_seq != -1:
                    par_i, par_a = seq_to_infoset_action[p][parent_seq]
                    par_children = infosets_by_player[p][par_i].child_infosets_by_action[par_a]
                    if i_idx not in par_children:
                        par_children.append(i_idx)
            else:
                i_idx = key_to_idx[p][key]
                iset = infosets_by_player[p][i_idx]
                # Perfect recall sanity check
                assert iset.parent_seq == parent_seq, f"Imperfect recall at {key}: {iset.parent_seq} vs {parent_seq}"
                assert iset.legal_actions == legal

            node = HistoryNode(
                node_id=nid,
                node_type=2,
                player=p,
                infoset_idx=i_idx,
                children=[],
            )
            nodes.append(node)
            iset.histories.append(nid)

            ch_ids = []
            for a_loc, act in enumerate(legal):
                s_id = iset.seq_ids[a_loc]
                nxt = state.child(act)
                player_paths[p].append((i_idx, a_loc, s_id))
                ch_ids.append(dfs(nxt, player_paths))
                player_paths[p].pop()
            node.children = ch_ids
            return nid

        dfs(game.new_initial_state(), [[] for _ in range(num_players)])
        num_seqs = [len(seq_to_infoset_action[p]) for p in range(num_players)]
        return cls(
            name=game_name,
            num_players=num_players,
            nodes=nodes,
            infosets_by_player=infosets_by_player,
            num_seqs_by_player=num_seqs,
            seq_to_infoset_action=seq_to_infoset_action,
            pyspiel_game=game,
        )

    @classmethod
    def make_extended_shapleys_game(cls) -> "ExactGameTree":
        """Construct the 2-player Extended Shapley's Game (Morrill et al., 2021b / 2012.05874).

        Structure (2-stage general-sum imperfect-information game designed specifically
        to separate EFCE from EFCCE/CCE and memoryless local swap-RM):
          - Stage 1 (Simultaneous, turn-based): P0 chooses a0 in {R=0, P=1, S=2};
            P1 (without seeing a0) chooses a1 in {R=0, P=1, S=2}.
          - Payoff & Stage 2:
            - Classic Shapley outcomes:
              - If (a0, a1) is a win for P0 ((0,2),(1,0),(2,1)): P0 gets +1, P1 gets 0, game ends.
              - If (a0, a1) is a win for P1 ((0,1),(1,2),(2,0)): P0 gets 0, P1 gets +1, game ends.
              - If a0 == a1 (tie), game enters Stage 2 where P0 knows a0 (and knows a tie occurred!)
                and P1 knows a1 (and knows a tie occurred!):
                P0 chooses b0 in {Cooperate=0, Defect=1}, P1 (not seeing b0) chooses b1 in {Cooperate=0, Defect=1}:
                Payoffs: (C,C) -> (0.4, 0.4); (C,D) -> (-1.0, 0.9); (D,C) -> (0.9, -1.0); (D,D) -> (-0.5, -0.5).
          Wait: also include an asymmetric entry option for P0 before Shapley so P0 has
          a multi-step trigger continuation:
            - Root: P0 chooses {Enter_Shapley=0, Safe_Small=1}; if Safe_Small, (0.35, 0.35).
            - In Enter_Shapley, P0 and P1 play the 2-stage game above.
          This guarantees genuine multi-step trigger paths (depth 3 for P0, depth 2 for P1),
          general-sum non-zero-sum coordination, and clean separation between External-CFR,
          Local-Swap-RM, and EFCE!
        """
        num_players = 2
        nodes: List[HistoryNode] = []
        infosets_by_player: List[List[InfosetData]] = [[], []]
        key_to_idx: List[Dict[str, int]] = [{}, {}]
        seq_to_infoset_action: List[List[Tuple[int, int]]] = [[], []]

        def get_or_create_iset(p: int, key: str, legal: List[int], path_p: List[Tuple[int, int, int]]) -> int:
            parent_seq = path_p[-1][2] if path_p else -1
            if key not in key_to_idx[p]:
                i_idx = len(infosets_by_player[p])
                key_to_idx[p][key] = i_idx
                seq_ids = []
                for a_loc in range(len(legal)):
                    s_id = len(seq_to_infoset_action[p])
                    seq_to_infoset_action[p].append((i_idx, a_loc))
                    seq_ids.append(s_id)
                iset = InfosetData(
                    idx=i_idx,
                    player=p,
                    key=key,
                    legal_actions=legal,
                    parent_seq=parent_seq,
                    depth=len(path_p),
                    ancestor_infosets=[t[0] for t in path_p],
                    ancestor_actions=[t[1] for t in path_p],
                    seq_ids=seq_ids,
                    child_infosets_by_action=[[] for _ in legal],
                    histories=[],
                )
                infosets_by_player[p].append(iset)
                if parent_seq != -1:
                    par_i, par_a = seq_to_infoset_action[p][parent_seq]
                    par_ch = infosets_by_player[p][par_i].child_infosets_by_action[par_a]
                    if i_idx not in par_ch:
                        par_ch.append(i_idx)
                return i_idx
            return key_to_idx[p][key]

        def add_terminal(ret: List[float], paths: List[List[Tuple[int, int, int]]]) -> int:
            nid = len(nodes)
            last_seq = [paths[p][-1][2] if paths[p] else -1 for p in range(2)]
            nodes.append(HistoryNode(nid, 0, -1, -1, returns=ret, last_player_seq=last_seq))
            return nid

        def build_stage2_p1(a0: int, a1: int, b0: int, paths: List[List[Tuple[int, int, int]]]) -> int:
            key = f"P1:s2:a1={a1}"
            i_idx = get_or_create_iset(1, key, [0, 1], paths[1])
            nid = len(nodes)
            node = HistoryNode(nid, 2, 1, i_idx, children=[])
            nodes.append(node)
            infosets_by_player[1][i_idx].histories.append(nid)
            ch = []
            payoffs_s2 = {
                (0, 0): [0.4, 0.4],
                (0, 1): [-1.0, 0.9],
                (1, 0): [0.9, -1.0],
                (1, 1): [-0.5, -0.5],
            }
            for b1 in [0, 1]:
                s_id = infosets_by_player[1][i_idx].seq_ids[b1]
                paths[1].append((i_idx, b1, s_id))
                ch.append(add_terminal(payoffs_s2[(b0, b1)], paths))
                paths[1].pop()
            node.children = ch
            return nid

        def build_stage2_p0(a0: int, a1: int, paths: List[List[Tuple[int, int, int]]]) -> int:
            key = f"P0:s2:a0={a0}"
            i_idx = get_or_create_iset(0, key, [0, 1], paths[0])
            nid = len(nodes)
            node = HistoryNode(nid, 2, 0, i_idx, children=[])
            nodes.append(node)
            infosets_by_player[0][i_idx].histories.append(nid)
            ch = []
            for b0 in [0, 1]:
                s_id = infosets_by_player[0][i_idx].seq_ids[b0]
                paths[0].append((i_idx, b0, s_id))
                ch.append(build_stage2_p1(a0, a1, b0, paths))
                paths[0].pop()
            node.children = ch
            return nid

        def build_stage1_p1(a0: int, paths: List[List[Tuple[int, int, int]]]) -> int:
            key = "P1:s1"
            i_idx = get_or_create_iset(1, key, [0, 1, 2], paths[1])
            nid = len(nodes)
            node = HistoryNode(nid, 2, 1, i_idx, children=[])
            nodes.append(node)
            infosets_by_player[1][i_idx].histories.append(nid)
            ch = []
            for a1 in [0, 1, 2]:
                s_id = infosets_by_player[1][i_idx].seq_ids[a1]
                paths[1].append((i_idx, a1, s_id))
                if (a0 - a1) % 3 == 1:  # P0 wins Shapley
                    ch.append(add_terminal([1.0, 0.0], paths))
                elif (a1 - a0) % 3 == 1:  # P1 wins Shapley
                    ch.append(add_terminal([0.0, 1.0], paths))
                else:  # tie -> stage 2
                    ch.append(build_stage2_p0(a0, a1, paths))
                paths[1].pop()
            node.children = ch
            return nid

        def build_stage1_p0(paths: List[List[Tuple[int, int, int]]]) -> int:
            key = "P0:s1"
            i_idx = get_or_create_iset(0, key, [0, 1, 2], paths[0])
            nid = len(nodes)
            node = HistoryNode(nid, 2, 0, i_idx, children=[])
            nodes.append(node)
            infosets_by_player[0][i_idx].histories.append(nid)
            ch = []
            for a0 in [0, 1, 2]:
                s_id = infosets_by_player[0][i_idx].seq_ids[a0]
                paths[0].append((i_idx, a0, s_id))
                ch.append(build_stage1_p1(a0, paths))
                paths[0].pop()
            node.children = ch
            return nid

        # Root: P0 chooses Enter(0) or OptOut(1)
        paths: List[List[Tuple[int, int, int]]] = [[], []]
        root_i = get_or_create_iset(0, "P0:root", [0, 1], paths[0])
        root_nid = len(nodes)
        root_node = HistoryNode(root_nid, 2, 0, root_i, children=[])
        nodes.append(root_node)
        infosets_by_player[0][root_i].histories.append(root_nid)
        root_ch = []
        # Action 0: Enter Shapley
        paths[0].append((root_i, 0, infosets_by_player[0][root_i].seq_ids[0]))
        root_ch.append(build_stage1_p0(paths))
        paths[0].pop()
        # Action 1: OptOut (below correlated payoff, below 1/3 Nash value so entry is active)
        paths[0].append((root_i, 1, infosets_by_player[0][root_i].seq_ids[1]))
        root_ch.append(add_terminal([0.20, 0.20], paths))
        paths[0].pop()
        root_node.children = root_ch

        num_seqs = [len(seq_to_infoset_action[p]) for p in range(2)]
        return cls(
            name="extended_shapleys_game",
            num_players=2,
            nodes=nodes,
            infosets_by_player=infosets_by_player,
            num_seqs_by_player=num_seqs,
            seq_to_infoset_action=seq_to_infoset_action,
            pyspiel_game=None,
        )

    # -----------------------------------------------------------------------
    # Behavioral <-> Sequence-Form Conversions
    # -----------------------------------------------------------------------

    def uniform_behavioral(self, player: int) -> List[np.ndarray]:
        return [
            np.full(len(iset.legal_actions), 1.0 / len(iset.legal_actions), dtype=np.float64)
            for iset in self.infosets_by_player[player]
        ]

    def behavioral_to_sequence(self, player: int, behav: List[np.ndarray]) -> np.ndarray:
        """Convert behavioral strategy list[ndarray] to sequence-form realization vector x."""
        n_seqs = self.num_seqs_by_player[player]
        x = np.zeros(n_seqs, dtype=np.float64)
        isets = self.infosets_by_player[player]
        for i_idx in self.infoset_topo[player]:
            iset = isets[i_idx]
            parent_reach = 1.0 if iset.parent_seq == -1 else x[iset.parent_seq]
            b = behav[i_idx]
            for a_loc, s_id in enumerate(iset.seq_ids):
                x[s_id] = parent_reach * float(b[a_loc])
        return x

    def to_pyspiel_tabular_policy(self, profile: List[List[np.ndarray]]) -> pyspiel.TabularPolicy:
        d = {}
        for p in range(self.num_players):
            for iset in self.infosets_by_player[p]:
                b = profile[p][iset.idx]
                d[iset.key] = [(a, float(b[a_loc])) for a_loc, a in enumerate(iset.legal_actions)]
        return pyspiel.TabularPolicy(d)

    # -----------------------------------------------------------------------
    # Sequence-Form Utility Vector u^(t) and Counterfactual Reaches P_{-i, c}
    # -----------------------------------------------------------------------

    def compute_sequence_utility_and_reaches(
        self,
        profile: List[List[np.ndarray]],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        """Single tree pass computing for ALL players p:
          - u_seq[p]: shape (num_seqs[p],), sequence-form payoff gradient such that
                      E[u_p(y_p, pi_{-p})] = <u_seq[p], y_p> for any y_p in Q_p
                      (plus root_const[p] if game can terminate without player p acting).
          - opp_chance_reach_iset[p]: shape (num_isets[p],), sum_{h in I} P_{-p, c}(h).
          - on_policy_values[p]: exact expected payoff of player p under profile.
        """
        n_p = self.num_players
        u_seq = [np.zeros(self.num_seqs_by_player[p], dtype=np.float64) for p in range(n_p)]
        opp_reach_iset = [np.zeros(len(self.infosets_by_player[p]), dtype=np.float64) for p in range(n_p)]
        on_policy_vals = [0.0] * n_p

        # Recursive DFS carrying per-player reach probabilities and chance reach
        def dfs(nid: int, reaches: List[float], chance_reach: float) -> None:
            node = self.nodes[nid]
            if node.node_type == 0:
                # Terminal
                full_prob = chance_reach
                for r in reaches:
                    full_prob *= r
                for p in range(n_p):
                    ret_p = node.returns[p]
                    on_policy_vals[p] += full_prob * ret_p
                    s_last = node.last_player_seq[p]
                    if s_last != -1:
                        opp_c = chance_reach
                        for q in range(n_p):
                            if q != p:
                                opp_c *= reaches[q]
                        u_seq[p][s_last] += opp_c * ret_p
                return

            if node.node_type == 1:
                for pr, cid in zip(node.chance_probs, node.children):
                    if pr > 0.0:
                        dfs(cid, reaches, chance_reach * pr)
                return

            p = node.player
            i_idx = node.infoset_idx
            # Accumulate P_{-p, c}(h) for this infoset
            opp_c = chance_reach
            for q in range(n_p):
                if q != p:
                    opp_c *= reaches[q]
            opp_reach_iset[p][i_idx] += opp_c

            b = profile[p][i_idx]
            old_r = reaches[p]
            for a_loc, cid in enumerate(node.children):
                prob = float(b[a_loc])
                reaches[p] = old_r * prob
                # Even if prob == 0, we MUST still traverse to compute u_seq[p] (counterfactual utility)!
                # Only skip if opp_c == 0 AND all other reaches * chance == 0? No: other players might
                # still need u_seq[q] if reaches[p] == 0? If reaches[p] == 0, other players q != p get 0
                # contribution from this branch, ONLY player p still needs u_seq[p].
                # Checking if chance_reach > 0 is sufficient; full traversal is tiny for Tier-A.
                dfs(cid, reaches, chance_reach)
            reaches[p] = old_r

        dfs(0, [1.0] * n_p, 1.0)
        return u_seq, opp_reach_iset, on_policy_vals

    # -----------------------------------------------------------------------
    # Exact EFCE, Single-Trigger EFCE, EFCCE, and NFCCE Evaluator
    # -----------------------------------------------------------------------

    def evaluate_correlation_device(
        self,
        weights: Sequence[float],
        profiles: Sequence[List[List[np.ndarray]]],
        verify_cpp_cce: bool = False,
    ) -> Dict[str, object]:
        """Exact float64 evaluation of a correlated distribution mu = sum_j alpha_j * pi^(j).

        Computes:
          - efce_gap: sum_p EFCE-Regret_p^full(mu) (full extensive-form trigger deviations,
                      allowing independent optimal trigger/obey decisions at incompatible infosets)
          - efce_single_trigger_gap: sum_p max_{sigma in Sigma_p*} Delta_p(sigma)
          - efcce_gap: sum_p EFCCE-Regret_p(mu) (deviate before seeing action at any infoset)
          - nfcce_gap: sum_p NFCCE-Regret_p(mu) (deviate at root before any recommendation)
          - on_policy_values: [V_0(mu), ..., V_{N-1}(mu)]
          - social_welfare: sum_p V_p(mu)
          - per_player_efce, per_player_efcce, per_player_nfcce
          - cpp_cce_diff (optional cross-check against pyspiel.cce_dist)
        """
        K = len(profiles)
        alphas = np.asarray(weights, dtype=np.float64)
        alphas = alphas / float(alphas.sum())
        n_p = self.num_players

        # Step 1: Aggregate sequence-form quantities across j = 1..K:
        # For player p:
        #   - E_u_nfcce[p][s] = sum_j alpha_j * u_seq^(j)[p][s]
        #   - For each trigger sigma = (I_trig, a_trig) of player p:
        #       E_u_trig[p][sigma][s'] = sum_j alpha_j * x_p^(j)[sigma] * u_seq^(j)[p][s']
        #         for all s' in subtree of I_trig!
        #   - For each infoset I_trig of player p (for EFCCE):
        #       E_u_iset[p][I_trig][s'] = sum_j alpha_j * x_p^(j)[parent(I_trig)] * u_seq^(j)[p][s']
        #         for all s' in subtree of I_trig!
        # Notice we can compute u_seq^(j)[p] and x_p^(j) for each j in one pass, then aggregate
        # via matrix multiplication (BLAS) in milliseconds!

        U_all = [np.zeros((K, self.num_seqs_by_player[p]), dtype=np.float64) for p in range(n_p)]
        X_all = [np.zeros((K, self.num_seqs_by_player[p]), dtype=np.float64) for p in range(n_p)]
        on_vals = np.zeros(n_p, dtype=np.float64)

        for j in range(K):
            u_j, _, v_j = self.compute_sequence_utility_and_reaches(profiles[j])
            for p in range(n_p):
                U_all[p][j] = u_j[p]
                X_all[p][j] = self.behavioral_to_sequence(p, profiles[j][p])
                on_vals[p] += alphas[j] * v_j[p]

        res = self.evaluate_from_cached_sequences(alphas, U_all, X_all, on_vals)

        if verify_cpp_cce and self.pyspiel_game is not None:
            mu_cpp = [(float(alphas[j]), self.to_pyspiel_tabular_policy(profiles[j])) for j in range(K)]
            cpp_info = pyspiel.cce_dist(self.pyspiel_game, mu_cpp)
            res["cpp_cce_dist"] = float(cpp_info.dist_value)
            res["cpp_cce_abs_diff"] = float(abs(cpp_info.dist_value - res["nfcce_gap"]))

        return res

    def evaluate_from_cached_sequences(
        self,
        alphas: np.ndarray,
        U_all: List[np.ndarray],
        X_all: List[np.ndarray],
        on_vals: np.ndarray,
    ) -> Dict[str, object]:
        """Exact float64 EFCE/EFCCE/NFCCE evaluation from precomputed (U_all, X_all, on_vals)
        avoiding redundant DFS traversals across checkpoints (~100x faster).
        """
        alphas = np.asarray(alphas, dtype=np.float64)
        alphas = alphas / float(alphas.sum())
        n_p = self.num_players

        per_player_efce = []
        per_player_efce_single = []
        per_player_efcce = []
        per_player_nfcce = []

        for p in range(n_p):
            isets = self.infosets_by_player[p]
            n_isets = len(isets)
            n_seqs = self.num_seqs_by_player[p]
            topo = self.infoset_topo[p]

            WU = U_all[p] * alphas[:, None]  # (K, n_seqs)

            # 1) Exact NFCCE best response
            u_bar = WU.sum(axis=0)
            v_br_iset = np.zeros(n_isets, dtype=np.float64)
            for i_idx in reversed(topo):
                iset = isets[i_idx]
                best_q = -np.inf
                for a_loc, s_id in enumerate(iset.seq_ids):
                    q_val = u_bar[s_id]
                    for c in iset.child_infosets_by_action[a_loc]:
                        q_val += v_br_iset[c]
                    if q_val > best_q:
                        best_q = q_val
                v_br_iset[i_idx] = best_q
            v_on_from_seqs = float(np.sum(WU * X_all[p]))
            const_no_action = float(on_vals[p] - v_on_from_seqs)
            nfcce_br = const_no_action + float(sum(v_br_iset[r] for r in self.root_infosets[p]))
            per_player_nfcce.append(max(0.0, nfcce_br - float(on_vals[p])))

            # 2) Exact Trigger-conditioned utility matrix M_trig = X_all[p].T @ WU
            M_trig = X_all[p].T @ WU

            V_dev_seq = np.zeros(n_seqs, dtype=np.float64)
            V_on_seq = np.zeros(n_seqs, dtype=np.float64)

            seq_on_contrib = np.sum(WU * X_all[p], axis=0)
            for s_id in range(n_seqs):
                V_on_seq[s_id] = float(seq_on_contrib[self.subtree_seqs_of_seq[p][s_id]].sum())

            for i_trig in range(n_isets):
                sub_isets = self.subtree_infosets[p][i_trig]
                trig_seqs = isets[i_trig].seq_ids
                m_trig = len(trig_seqs)
                v_sub: Dict[int, np.ndarray] = {}
                for i_cur in reversed(sub_isets):
                    iset_cur = isets[i_cur]
                    best_vec = np.full(m_trig, -np.inf, dtype=np.float64)
                    for a_loc, s_cur in enumerate(iset_cur.seq_ids):
                        q_vec = M_trig[trig_seqs, s_cur].copy()
                        for c in iset_cur.child_infosets_by_action[a_loc]:
                            q_vec += v_sub[c]
                        best_vec = np.maximum(best_vec, q_vec)
                    v_sub[i_cur] = best_vec
                for a_loc, s_trig in enumerate(trig_seqs):
                    V_dev_seq[s_trig] = float(v_sub[i_trig][a_loc])

            single_trig_gain = float(np.max(V_dev_seq - V_on_seq)) if n_seqs > 0 else 0.0
            per_player_efce_single.append(max(0.0, single_trig_gain))

            V_efce_iset = np.zeros(n_isets, dtype=np.float64)
            for i_idx in reversed(topo):
                iset = isets[i_idx]
                total_i = 0.0
                for a_loc, s_id in enumerate(iset.seq_ids):
                    v_obey = float(seq_on_contrib[s_id])
                    for c in iset.child_infosets_by_action[a_loc]:
                        v_obey += V_efce_iset[c]
                    total_i += max(v_obey, float(V_dev_seq[s_id]))
                V_efce_iset[i_idx] = total_i
            efce_br = const_no_action + float(sum(V_efce_iset[r] for r in self.root_infosets[p]))
            per_player_efce.append(max(0.0, efce_br - float(on_vals[p])))

            # 3) Exact EFCCE bottom-up DP
            V_dev_iset = np.zeros(n_isets, dtype=np.float64)
            for i_trig in range(n_isets):
                sub_isets = self.subtree_infosets[p][i_trig]
                u_row = M_trig[isets[i_trig].seq_ids, :].sum(axis=0)
                v_sub_c: Dict[int, float] = {}
                for i_cur in reversed(sub_isets):
                    iset_cur = isets[i_cur]
                    best_q = -np.inf
                    for a_loc, s_cur in enumerate(iset_cur.seq_ids):
                        q_val = float(u_row[s_cur])
                        for c in iset_cur.child_infosets_by_action[a_loc]:
                            q_val += v_sub_c[c]
                        if q_val > best_q:
                            best_q = q_val
                    v_sub_c[i_cur] = best_q
                V_dev_iset[i_trig] = v_sub_c[i_trig]

            V_efcce_iset = np.zeros(n_isets, dtype=np.float64)
            for i_idx in reversed(topo):
                iset = isets[i_idx]
                v_obey_i = 0.0
                for a_loc, s_id in enumerate(iset.seq_ids):
                    v_obey_i += float(seq_on_contrib[s_id])
                    for c in iset.child_infosets_by_action[a_loc]:
                        v_obey_i += V_efcce_iset[c]
                V_efcce_iset[i_idx] = max(v_obey_i, float(V_dev_iset[i_idx]))
            efcce_br = const_no_action + float(sum(V_efcce_iset[r] for r in self.root_infosets[p]))
            per_player_efcce.append(max(0.0, efcce_br - float(on_vals[p])))

        return {
            "efce_gap": float(sum(per_player_efce)),
            "efce_single_trigger_gap": float(sum(per_player_efce_single)),
            "efcce_gap": float(sum(per_player_efcce)),
            "nfcce_gap": float(sum(per_player_nfcce)),
            "per_player_efce": [float(x) for x in per_player_efce],
            "per_player_efce_single": [float(x) for x in per_player_efce_single],
            "per_player_efcce": [float(x) for x in per_player_efcce],
            "per_player_nfcce": [float(x) for x in per_player_nfcce],
            "on_policy_values": [float(x) for x in on_vals],
            "social_welfare": float(np.sum(on_vals)),
        }


# ---------------------------------------------------------------------------
# Trigger Transformation phi(x) Operator (exact ground-truth verifier)
# ---------------------------------------------------------------------------

def apply_trigger_transformation_exact(
    tree: ExactGameTree,
    player: int,
    x: np.ndarray,
    weights_raw: np.ndarray,
    sub_policies: Dict[int, Dict[int, np.ndarray]],
) -> np.ndarray:
    """Compute phi(x) = sum_{sigma in Sigma*} lambda_sigma * phi_{sigma -> q_sigma}(x)
    directly from the definition of EFCE trigger deviations (Farina et al. 2021 Def. 2.3).

    Used as the independent ground-truth fixed-point residual check ||phi(x) - x||_1.
    """
    n_seqs = tree.num_seqs_by_player[player]
    isets = tree.infosets_by_player[player]
    topo = tree.infoset_topo[player]
    Z = float(np.sum(weights_raw))
    if Z <= 0.0:
        lam = np.full(n_seqs, 1.0 / n_seqs, dtype=np.float64)
    else:
        lam = np.asarray(weights_raw, dtype=np.float64) / Z

    phi_x = np.zeros(n_seqs, dtype=np.float64)
    for trig_s in range(n_seqs):
        w_s = float(lam[trig_s])
        if w_s == 0.0:
            continue
        i_trig, _ = tree.seq_to_infoset_action[player][trig_s]
        # Start from y = x everywhere EXCEPT subtree strictly under trig_s is removed
        # and replaced by x[trig_s] * q_{trig_s} over subtree rooted at i_trig!
        y = x.copy()
        # Subtract original continuation mass under trigger sequence trig_s
        for s_desc in tree.subtree_seqs_of_seq[player][trig_s]:
            y[s_desc] -= x[s_desc]

        # Add triggered deviation mass x[trig_s] * q_{trig_s} over subtree rooted at i_trig
        x_trig = float(x[trig_s])
        if x_trig != 0.0:
            q_reach: Dict[int, float] = {}
            sub_isets = tree.subtree_infosets[player][i_trig]
            q_pol = sub_policies[trig_s]
            for i_cur in sub_isets:
                iset_cur = isets[i_cur]
                if i_cur == i_trig:
                    r_cur = x_trig
                else:
                    r_cur = q_reach.get(iset_cur.parent_seq, 0.0)
                b_q = q_pol[i_cur]
                for a_loc, s_cur in enumerate(iset_cur.seq_ids):
                    val = r_cur * float(b_q[a_loc])
                    q_reach[s_cur] = val
                    y[s_cur] += val
        phi_x += w_s * y
    return phi_x


# ---------------------------------------------------------------------------
# Full-Tree Farina et al. (2021) Alg. 4 Fixed-Point Solver (Global lambda)
# ---------------------------------------------------------------------------

def solve_fixed_point_full_tree(
    tree: ExactGameTree,
    player: int,
    weights_raw: np.ndarray,
    sub_policies: Dict[int, Dict[int, np.ndarray]],
    delta_erg: float = 0.0,
) -> Tuple[List[np.ndarray], np.ndarray, Dict[str, float]]:
    """Exact Farina et al. (2021, arXiv:2104.01520) Alg. 4 top-down full-tree fixed point
    using globally normalized lambda = weights_raw / sum(weights_raw).
    """
    n_seqs = tree.num_seqs_by_player[player]
    isets = tree.infosets_by_player[player]
    topo = tree.infoset_topo[player]
    Z_global = float(np.sum(weights_raw))
    if Z_global <= 0.0:
        lam = np.full(n_seqs, 1.0 / n_seqs, dtype=np.float64)
    else:
        lam = np.asarray(weights_raw, dtype=np.float64) / Z_global

    behav: List[np.ndarray] = [np.empty(0, dtype=np.float64)] * len(isets)
    x = np.zeros(n_seqs, dtype=np.float64)
    # Track z[trig_s][seq_p] = x[trig_s] * q_{trig_s}[seq_p] for ancestor triggers
    z_reach: Dict[Tuple[int, int], float] = {}  # (trig_s, parent_seq) -> float

    max_col_err = 0.0
    max_local_res = 0.0

    for i_idx in topo:
        iset = isets[i_idx]
        m = len(iset.legal_actions)
        x_p = 1.0 if iset.parent_seq == -1 else float(x[iset.parent_seq])

        if x_p <= 1e-12:
            # Unreachable or near-zero reach infoset (P0-3): uniform fallback before quotient
            b = np.full(m, 1.0 / m, dtype=np.float64)
        else:
            # Ancestor triggers: all (I_k, a') for k < d, a' in A(I_k)
            # Sum of ancestor path weights sum_{k < d} lam[(I_k, a_k)]
            anc_path_lam_sum = 0.0
            anc_vec = np.zeros(m, dtype=np.float64)
            for k in range(iset.depth):
                i_k = iset.ancestor_infosets[k]
                a_k = iset.ancestor_actions[k]
                anc_path_lam_sum += float(lam[isets[i_k].seq_ids[a_k]])
                for s_trig in isets[i_k].seq_ids:
                    w_t = float(lam[s_trig])
                    if w_t == 0.0:
                        continue
                    z_val = z_reach.get((s_trig, iset.parent_seq), 0.0)
                    if z_val > 0.0:
                        anc_vec += (w_t * (z_val / x_p)) * sub_policies[s_trig][i_idx]

            W = np.zeros((m, m), dtype=np.float64)
            for a_c, s_c in enumerate(iset.seq_ids):
                lam_c = float(lam[s_c])
                W[:, a_c] = anc_vec + lam_c * sub_policies[s_c][i_idx]
                W[a_c, a_c] += 1.0 - anc_path_lam_sum - lam_c

            col_err = float(np.max(np.abs(W.sum(axis=0) - 1.0)))
            max_col_err = max(max_col_err, col_err)
            b, local_res = solve_column_stochastic_stationary(W, delta_erg=delta_erg)
            max_local_res = max(max_local_res, local_res)

        behav[i_idx] = b
        # First assign ALL x[s_id] at current infoset before initializing z_reach for current triggers!
        for a_loc, s_id in enumerate(iset.seq_ids):
            x[s_id] = x_p * float(b[a_loc])
        for a_loc, s_id in enumerate(iset.seq_ids):
            # Propagate z[(trig_s, s_id)] for all ancestor triggers AND current triggers at i_idx
            for k in range(iset.depth):
                i_k = iset.ancestor_infosets[k]
                for s_trig in isets[i_k].seq_ids:
                    z_prev = z_reach.get((s_trig, iset.parent_seq), 0.0)
                    if z_prev > 0.0:
                        z_reach[(s_trig, s_id)] = z_prev * float(sub_policies[s_trig][i_idx][a_loc])
            for s_trig in iset.seq_ids:
                # At triggering infoset i_idx, reach starts at x[s_trig]
                z_reach[(s_trig, s_id)] = x[s_trig] * float(sub_policies[s_trig][i_idx][a_loc])

    stats = {
        "max_col_stochastic_err": max_col_err,
        "max_local_fp_res": max_local_res,
    }
    return behav, x, stats


# ---------------------------------------------------------------------------
# AR106-05 Theorem 1: Path-Local O(D * A) Scale-Invariant Fixed-Point Solver
# ---------------------------------------------------------------------------

def solve_fixed_point_path_local_single_path(
    tree: ExactGameTree,
    player: int,
    target_iset_idx: int,
    weight_fn: Callable[[int], float],
    sub_policy_fn: Callable[[int, int], np.ndarray],
    delta_erg: float = 0.0,
    ablation_mode: str = "exact",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute the EXACT behavioral strategy b(I_d) along a SINGLE sampled path
    prefix (I_0, a_0, ..., I_{d-1}, a_{d-1}, I_d) using ONLY the <= (d+1)*A
    triggers along that path — ZERO access to any off-path infosets or Z_global!

    ablation_mode:
      - "exact": Theorem 1 single-scalar Z_path(I_d) normalization retaining zero-rho
                 triggers + exact unnormalized reach numerator z propagation + ancestor-mass projection.
      - "bad_per_depth_norm": Counterexample ablation normalizing weights separately at each depth k.
      - "bad_drop_zero_rho": Counterexample ablation dropping triggers with z == 0 from Z_path.
    """
    isets = tree.infosets_by_player[player]
    target = isets[target_iset_idx]
    path_isets = list(target.ancestor_infosets) + [target_iset_idx]
    path_actions = list(target.ancestor_actions)  # length d

    # State maintained along the trajectory prefix (size O(d * A)):
    #   x_p: unnormalized sequence reach x[sigma_p] along path (starts at 1.0)
    #   active_z: list of (trig_seq_id, raw_weight, z_val) for triggers from k < step
    #   anc_path_raw_sum: sum_{k < step} w[(I_k, a_k)]
    #   anc_all_raw_sum: sum_{k < step, a' in A(I_k)} w[(I_k, a')]
    x_p = 1.0
    active_triggers: List[Tuple[int, float, float]] = []  # (trig_s, w_raw, z_val)
    anc_path_raw_sum = 0.0
    anc_all_raw_sum = 0.0
    # For bad_per_depth_norm counterexample:
    depth_norm_triggers: List[Tuple[int, float, float]] = []
    depth_norm_path_sum = 0.0

    max_col_err = 0.0
    max_local_res = 0.0
    b_cur = np.empty(0, dtype=np.float64)

    for step, i_cur in enumerate(path_isets):
        iset = isets[i_cur]
        m = len(iset.legal_actions)
        cur_weights = [max(0.0, float(weight_fn(s_id))) for s_id in iset.seq_ids]
        cur_sum = float(sum(cur_weights))

        if x_p <= 1e-12:
            b_cur = np.full(m, 1.0 / m, dtype=np.float64)
        elif ablation_mode == "exact":
            # Single local scalar Z_path(I_step) retaining ALL ancestor & current triggers (incl. zero-rho)
            Z_path = anc_all_raw_sum + cur_sum
            if Z_path <= 1e-30:
                # All weights on path are 0 -> uniform triggers along path (or identity -> uniform)
                # Note: in global full-tree solver, if w=0 on path and >0 elsewhere,
                # lam_path = 0 => W = I (every b is a fixed point, canonical closed-class gives uniform).
                b_cur = np.full(m, 1.0 / m, dtype=np.float64)
            else:
                inv_Z = 1.0 / Z_path
                anc_path_tilde = anc_path_raw_sum * inv_Z

                # Compute unnormalized ancestor contribution using rho_hat = z / x_p
                # Enforce exact ancestor-mass invariant sum_{k<d, a'} tilde_lam * rho_hat == anc_path_tilde
                anc_mass = 0.0
                anc_vec = np.zeros(m, dtype=np.float64)
                for s_trig, w_raw, z_val in active_triggers:
                    if w_raw > 0.0 and z_val > 0.0:
                        coeff = (w_raw * inv_Z) * (z_val / x_p)
                        anc_mass += coeff
                        anc_vec += coeff * sub_policy_fn(s_trig, i_cur)

                if anc_mass > 0.0 and anc_path_tilde > 0.0:
                    # Exact column-stochastic ancestor-mass projection (removes tiny FP rounding drift)
                    anc_vec *= (anc_path_tilde / anc_mass)
                elif anc_path_tilde > 0.0 and anc_mass == 0.0:
                    # Edge case: numeric underflow of z_val when x_p > 0; fallback uniform ancestor mass
                    anc_vec = np.full(m, anc_path_tilde / m, dtype=np.float64)

                W = np.zeros((m, m), dtype=np.float64)
                for a_c, s_c in enumerate(iset.seq_ids):
                    lam_c = cur_weights[a_c] * inv_Z
                    W[:, a_c] = anc_vec + lam_c * sub_policy_fn(s_c, i_cur)
                    W[a_c, a_c] += 1.0 - anc_path_tilde - lam_c

                col_err = float(np.max(np.abs(W.sum(axis=0) - 1.0)))
                max_col_err = max(max_col_err, col_err)
                b_cur, local_res = solve_column_stochastic_stationary(W, delta_erg=delta_erg)
                max_local_res = max(max_local_res, local_res)

        elif ablation_mode == "bad_per_depth_norm":
            # Intentional counterexample: normalize weights separately at each depth!
            denom_cur = cur_sum if cur_sum > 1e-30 else 1.0
            n_depths = step + 1
            anc_vec = np.zeros(m, dtype=np.float64)
            for s_trig, lam_d, z_val in depth_norm_triggers:
                if lam_d > 0.0 and z_val > 0.0:
                    anc_vec += (lam_d / n_depths) * (z_val / x_p) * sub_policy_fn(s_trig, i_cur)
            anc_path_tilde = depth_norm_path_sum / n_depths
            W = np.zeros((m, m), dtype=np.float64)
            for a_c, s_c in enumerate(iset.seq_ids):
                lam_c = (cur_weights[a_c] / denom_cur) / n_depths
                W[:, a_c] = anc_vec + lam_c * sub_policy_fn(s_c, i_cur)
                W[a_c, a_c] += max(0.0, 1.0 - anc_path_tilde - lam_c)
            W = np.maximum(W, 0.0)
            cs = W.sum(axis=0)
            W /= np.where(cs > 0, cs, 1.0)[None, :]
            b_cur, local_res = solve_column_stochastic_stationary(W, delta_erg=delta_erg)
            max_local_res = max(max_local_res, local_res)

        elif ablation_mode == "bad_drop_zero_rho":
            # Intentional counterexample: drop zero-rho triggers from Z_path!
            nz_anc_sum = sum(w_raw for _, w_raw, z_val in active_triggers if z_val > 0.0)
            Z_bad = nz_anc_sum + cur_sum
            if Z_bad <= 1e-30:
                b_cur = np.full(m, 1.0 / m, dtype=np.float64)
            else:
                inv_Z = 1.0 / Z_bad
                anc_path_tilde = anc_path_raw_sum * inv_Z
                anc_vec = np.zeros(m, dtype=np.float64)
                for s_trig, w_raw, z_val in active_triggers:
                    if w_raw > 0.0 and z_val > 0.0:
                        anc_vec += (w_raw * inv_Z) * (z_val / x_p) * sub_policy_fn(s_trig, i_cur)
                W = np.zeros((m, m), dtype=np.float64)
                for a_c, s_c in enumerate(iset.seq_ids):
                    lam_c = cur_weights[a_c] * inv_Z
                    W[:, a_c] = anc_vec + lam_c * sub_policy_fn(s_c, i_cur)
                    W[a_c, a_c] += 1.0 - anc_path_tilde - lam_c
                # Note: diagonal can even go NEGATIVE here! Clamp to show failure.
                col_err = float(np.max(np.abs(W.sum(axis=0) - 1.0)))
                max_col_err = max(max_col_err, col_err)
                W_clamped = np.maximum(W, 0.0)
                cs = W_clamped.sum(axis=0)
                W_clamped /= np.where(cs > 0, cs, 1.0)[None, :]
                b_cur, local_res = solve_column_stochastic_stationary(W_clamped, delta_erg=delta_erg)
                max_local_res = max(max_local_res, local_res)
        else:
            raise ValueError(f"Unknown ablation_mode: {ablation_mode}")

        # Advance along the path to step + 1 if not yet at target_iset_idx
        if step < len(path_actions):
            a_taken = path_actions[step]
            x_children = [x_p * float(b_cur[a_loc]) for a_loc in range(m)]
            new_active: List[Tuple[int, float, float]] = []
            for s_trig, w_raw, z_val in active_triggers:
                z_next = z_val * float(sub_policy_fn(s_trig, i_cur)[a_taken])
                new_active.append((s_trig, w_raw, z_next))
            for a_loc, s_trig in enumerate(iset.seq_ids):
                z_init = x_children[a_loc] * float(sub_policy_fn(s_trig, i_cur)[a_taken])
                new_active.append((s_trig, cur_weights[a_loc], z_init))
            active_triggers = new_active
            anc_path_raw_sum += cur_weights[a_taken]
            anc_all_raw_sum += cur_sum

            if ablation_mode == "bad_per_depth_norm":
                denom_cur = cur_sum if cur_sum > 1e-30 else 1.0
                new_dn = []
                for s_trig, lam_d, z_val in depth_norm_triggers:
                    new_dn.append((s_trig, lam_d, z_val * float(sub_policy_fn(s_trig, i_cur)[a_taken])))
                for a_loc, s_trig in enumerate(iset.seq_ids):
                    new_dn.append((s_trig, cur_weights[a_loc] / denom_cur,
                                   x_children[a_loc] * float(sub_policy_fn(s_trig, i_cur)[a_taken])))
                depth_norm_triggers = new_dn
                depth_norm_path_sum += cur_weights[a_taken] / denom_cur

            x_p = x_children[a_taken]

    return b_cur, {
        "max_col_stochastic_err": max_col_err,
        "max_local_fp_res": max_local_res,
    }


def solve_fixed_point_path_local_all_infosets(
    tree: ExactGameTree,
    player: int,
    weights_raw: np.ndarray,
    sub_policies: Dict[int, Dict[int, np.ndarray]],
    delta_erg: float = 0.0,
    ablation_mode: str = "exact",
) -> Tuple[List[np.ndarray], np.ndarray, Dict[str, float]]:
    """Evaluate every infoset INDEPENDENTLY using ONLY path-local single-path evaluation
    (verifying Theorem 1 uses zero global state or off-path triggers).
    """
    isets = tree.infosets_by_player[player]
    weight_fn = lambda s_id: float(weights_raw[s_id])
    sub_fn = lambda s_trig, i_cur: sub_policies[s_trig][i_cur]

    behav: List[np.ndarray] = []
    max_col_err = 0.0
    max_local_res = 0.0
    for i_idx in range(len(isets)):
        b_i, st = solve_fixed_point_path_local_single_path(
            tree=tree,
            player=player,
            target_iset_idx=i_idx,
            weight_fn=weight_fn,
            sub_policy_fn=sub_fn,
            delta_erg=delta_erg,
            ablation_mode=ablation_mode,
        )
        behav.append(b_i)
        max_col_err = max(max_col_err, st["max_col_stochastic_err"])
        max_local_res = max(max_local_res, st["max_local_fp_res"])

    x = tree.behavioral_to_sequence(player, behav)
    return behav, x, {
        "max_col_stochastic_err": max_col_err,
        "max_local_fp_res": max_local_res,
    }


# ---------------------------------------------------------------------------
# Marginalization helper (testing correlated mediator vs independent marginals)
# ---------------------------------------------------------------------------

def marginalize_correlation_device(
    tree: ExactGameTree,
    weights: Sequence[float],
    profiles: Sequence[List[List[np.ndarray]]],
) -> List[List[np.ndarray]]:
    """Compute the independent marginalized average behavioral strategy profile
    pi_bar_1 x ... x pi_bar_N using sequence-form reach averaging:
      x_bar_p = sum_j alpha_j * x_p^(j), then b_bar_p(I)[a] = x_bar_p[I,a] / x_bar_p[parent(I)].
    """
    K = len(profiles)
    alphas = np.asarray(weights, dtype=np.float64)
    alphas = alphas / float(alphas.sum())
    marg_profile: List[List[np.ndarray]] = []
    for p in range(tree.num_players):
        x_bar = np.zeros(tree.num_seqs_by_player[p], dtype=np.float64)
        for j in range(K):
            x_bar += alphas[j] * tree.behavioral_to_sequence(p, profiles[j][p])
        behav_p: List[np.ndarray] = []
        for iset in tree.infosets_by_player[p]:
            m = len(iset.legal_actions)
            vals = np.array([x_bar[s] for s in iset.seq_ids], dtype=np.float64)
            s = float(vals.sum())
            if s > 1e-30:
                behav_p.append(vals / s)
            else:
                behav_p.append(np.full(m, 1.0 / m, dtype=np.float64))
        marg_profile.append(behav_p)
    return marg_profile
