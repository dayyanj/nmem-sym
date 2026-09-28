"""render_reasoning_paths — path-level context rendering (T13x D2).

Pure unit tests (no DB): the renderer turns an activation result into causal/temporal
reasoning chains ("X --causes--> Y --prevents--> Z"), surfacing only paths that carry
causal/temporal reasoning and dropping associative-only walks.
"""
from nmem_sym.activation import ActivatedNode, ActivationResult, render_reasoning_paths


def _result(nodes):
    return ActivationResult(
        query="q", seed_nodes=[], activated_nodes=nodes, total_nodes=len(nodes),
        total_edges_traversed=0, elapsed_ms=0, hops_reached=0,
        budget_exhausted=False, timeout_hit=False,
    )


def _node(id, label, hop, path, edges_in):
    return ActivatedNode(id=id, label=label, node_type="concept", activation=0.5,
                         hop=hop, path=path, edges_in=edges_in)


def test_renders_causal_chain():
    # seed(1) --causes--> 2 --prevents--> 3
    n1 = _node(1, "stress", 0, [1], [])
    n2 = _node(2, "cortisol", 1, [1, 2], [{"source_id": 1, "edge_type": "causes"}])
    n3 = _node(3, "sleep", 2, [1, 2, 3], [{"source_id": 2, "edge_type": "prevents"}])
    out = render_reasoning_paths(_result([n1, n2, n3]))
    assert "Reasoning paths" in out
    assert "stress --causes--> cortisol --prevents--> sleep" in out


def test_temporal_chain_qualifies():
    n1 = _node(1, "sent message", 0, [1], [])
    n2 = _node(2, "got reply", 1, [1, 2], [{"source_id": 1, "edge_type": "temporal_after"}])
    out = render_reasoning_paths(_result([n1, n2]))
    assert "sent message --temporal_after--> got reply" in out


def test_associative_only_is_dropped():
    # related_to / co_activates carry no causal/temporal reasoning → not surfaced
    n1 = _node(1, "a", 0, [1], [])
    n2 = _node(2, "b", 1, [1, 2], [{"source_id": 1, "edge_type": "related_to"}])
    n3 = _node(3, "c", 1, [1, 3], [{"source_id": 1, "edge_type": "co_activates"}])
    assert render_reasoning_paths(_result([n1, n2, n3])) == ""


def test_empty_when_no_paths():
    assert render_reasoning_paths(_result([])) == ""
    assert render_reasoning_paths(_result([_node(1, "seed", 0, [1], [])])) == ""


def test_ranks_more_reasoning_first_and_caps():
    # one 2-hop all-causal path (2 reasoning edges) + several 1-hop causal (1 each)
    seed = _node(1, "root", 0, [1], [])
    deep_mid = _node(2, "mid", 1, [1, 2], [{"source_id": 1, "edge_type": "causes"}])
    deep_end = _node(3, "deep", 2, [1, 2, 3], [{"source_id": 2, "edge_type": "triggers"}])
    shallow = [
        _node(10 + i, f"s{i}", 1, [1, 10 + i], [{"source_id": 1, "edge_type": "causes"}])
        for i in range(6)
    ]
    out = render_reasoning_paths(_result([seed, deep_mid, deep_end] + shallow), max_paths=3)
    lines = [ln for ln in out.splitlines() if ln.startswith("- ")]
    assert len(lines) == 3                      # capped
    assert "root --causes--> mid --triggers--> deep" in lines[0]   # 2-reasoning-edge path ranks first


def test_max_paths_zero_returns_empty():
    n1 = _node(1, "a", 0, [1], [])
    n2 = _node(2, "b", 1, [1, 2], [{"source_id": 1, "edge_type": "causes"}])
    assert render_reasoning_paths(_result([n1, n2]), max_paths=0) == ""


def test_malformed_edge_entry_skips_that_path_only():
    # a valid causal path + one whose edge entry is missing edge_type (must not crash/erase all)
    good_b = _node(2, "b", 1, [1, 2], [{"source_id": 1, "edge_type": "causes"}])
    bad_c = _node(3, "c", 1, [1, 3], [{"source_id": 1}])   # no edge_type
    out = render_reasoning_paths(_result([_node(1, "a", 0, [1], []), good_b, bad_c]))
    assert "a --causes--> b" in out          # the good path survived
