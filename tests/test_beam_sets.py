"""Beam search works on rule sets: no set takes two beam slots, and the result is deterministic.

Toy pool (all rules of length 1; malware m*, benign b*; alpha = 2, beta = 0.2, width 2):

    A: 10 malware of its own
    B: 11 malware (c1-c5, d1-d5, x) and benign b2
    C: 9 malware (c1-c9) and benign b1
    D: 9 malware (d1-d9) and benign b1

C and D share their only benign sample, so {A, C, D} (J = 28 - 2 - 0.6 = 25.4) is the best set.
After depth 1 the beam holds A and B. An ordered-list beam then fills both slots with [A, B] and
[B, A], loses [A, C] and can only reach {A, B, C} (J = 20.4) at depth 3. The set beam keeps
{A, B} and {A, C} and finds {A, C, D}.
"""
import numpy as np

from rexgnn.rules import objective_J, label_masks, select_rules_beam

ALPHA, BETA, WIDTH, K = 2.0, 0.2, 2, 3


def toy():
    names = ([f"a{i}" for i in range(10)] + [f"c{i}" for i in range(1, 10)] + [f"d{i}" for i in range(1, 10)]
             + ["x", "b1", "b2"])
    pos = {n: i for i, n in enumerate(names)}
    covers = {
        "A": [f"a{i}" for i in range(10)],
        "B": [f"c{i}" for i in range(1, 6)] + [f"d{i}" for i in range(1, 6)] + ["x", "b2"],
        "C": [f"c{i}" for i in range(1, 10)] + ["b1"],
        "D": [f"d{i}" for i in range(1, 10)] + ["b1"],
    }
    fire = np.zeros((len(names), len(covers)), dtype=bool)
    for j, members in enumerate(covers.values()):
        fire[[pos[m] for m in members], j] = True
    labels = np.array([0 if n.startswith("b") else 1 for n in names])
    pool = [{"pattern": (name,), "length": 1} for name in covers]
    return pool, fire, labels, np.arange(len(names))


def ordered_list_beam(pool, fire, labels, train_idx, k, width, alpha, beta):
    """Beam over ordered rule lists (every ordering is a separate beam entry), used as a reference."""
    malware, benign = label_masks(labels, train_idx)
    beam, best, best_score = [([], 0.0)], [], -float("inf")
    for _ in range(k):
        ext = [(s + [i], objective_J(fire, s + [i], pool, malware, benign, alpha, beta))
               for s, _ in beam for i in range(len(pool)) if i not in s]
        ext.sort(key=lambda t: t[1], reverse=True)
        beam = ext[:width]
        if not beam:
            break
        if beam[0][1] > best_score:
            best, best_score = beam[0]
    return best, best_score


def test_beam_entries_are_distinct_sets():
    pool, fire, labels, train = toy()
    for width in (2, 3, 5):
        _, trace = select_rules_beam(pool, fire, labels, train, 4, width, ALPHA, BETA)
        for step in trace:
            sets = [frozenset(entry["rules"]) for entry in step["beam"]]
            assert len(sets) == len(set(sets)), step


def test_set_beam_finds_the_set_the_ordered_beam_misses():
    pool, fire, labels, train = toy()
    malware, benign = label_masks(labels, train)
    old, old_J = ordered_list_beam(pool, fire, labels, train, K, WIDTH, ALPHA, BETA)
    new, trace = select_rules_beam(pool, fire, labels, train, K, WIDTH, ALPHA, BETA)
    new_J = objective_J(fire, new, pool, malware, benign, ALPHA, BETA)
    assert set(old) == {0, 1, 2} and abs(old_J - 20.4) < 1e-9       # {A, B, C}
    assert set(new) == {0, 2, 3} and abs(new_J - 25.4) < 1e-9       # {A, C, D}
    assert trace[-1]["best_J"] == new_J
    # exhaustive check: {A, C, D} is the best subset of at most K rules
    from itertools import combinations
    best = max((objective_J(fire, list(c), pool, malware, benign, ALPHA, BETA), c)
               for r in range(1, K + 1) for c in combinations(range(len(pool)), r))
    assert set(best[1]) == set(new)


def test_beam_is_deterministic():
    pool, fire, labels, train = toy()
    first = select_rules_beam(pool, fire, labels, train, K, WIDTH, ALPHA, BETA)
    second = select_rules_beam(pool, fire, labels, train, K, WIDTH, ALPHA, BETA)
    assert first == second
