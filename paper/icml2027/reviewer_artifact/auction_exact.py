"""Exact restricted-auction reader. Python 3.10+, standard library only.

No simulator, deck files or experimental logs. Coins of different players are
independent. The two scores returned by a policy are NOT independent draws:
we sum over both deals before taking a worst legal East response.
"""

from fractions import Fraction as F
from itertools import combinations, product


# Columns: A, B. The keys are the standing contracts, not arbitrary messages.
SCORE = {"L": (20, -20), "H": (30, -40), "NT": (35, -40)}
BIDS = ("L", "H")
REPLIES = ("P", "D")
DEALS = (0, 1)
PRIOR = F(2, 3)


def views(visible):
    return BIDS if visible else ("*",)


def maps(keys, actions):
    keys = tuple(keys)
    for values in product(actions, repeat=len(keys)):
        yield dict(zip(keys, values))


def value(route, opening, south, east, r=PRIOR):
    """opening[z]=P(H|z), south[visible bid,reply]=P(keep), east[view]=reply."""
    total = F(0)
    for z, mass in enumerate((r, 1 - r)):
        for s, prob in zip(BIDS, (1 - opening[z], opening[z])):
            reply = east[s if route[1] == "1" else "*"]
            keep = south[s if route[0] == "1" else "*", reply]
            standing = SCORE[s][z] * (2 if reply == "D" else 1)
            total += mass * prob * (keep * standing + (1 - keep) * SCORE["NT"][z])
    return total


def responses(route, opening, south, r=PRIOR):
    """Pure maps in product order P,D (blind) or PP,PD,DP,DD (L then H)."""
    return tuple(value(route, opening, south, east, r)
                 for east in maps(views(route[1] == "1"), REPLIES))


def intersection(rows):
    """Three equations (a,b,c,d) mean ax+by+cv=d. Skip singular triples."""
    matrix = [list(map(F, row)) for row in rows]
    for i in range(3):
        pivot = next((j for j in range(i, 3) if matrix[j][i]), None)
        if pivot is None:
            return None
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        matrix[i] = [a / matrix[i][i] for a in matrix[i]]
        for j in range(3):
            if i != j:
                matrix[j] = [a - matrix[j][i] * b
                             for a, b in zip(matrix[j], matrix[i])]
    return tuple(row[-1] for row in matrix)


def optimal_with_pure_south(route, r=PRIOR):
    """Optimize over *mixed* North and pure South. Not an upper bound for 01."""
    if route not in ("00", "10", "11"):
        raise ValueError("A hidden bid and informed East can require South to mix.")
    answer = None
    keys = product(views(route[0] == "1"), REPLIES)
    for south in maps(keys, (0, 1)):
        # Solve max v over the unit square with v below every response plane.
        planes = [(1, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 0), (0, 1, 0, 1)]
        for east in maps(views(route[1] == "1"), REPLIES):
            c = value(route, (0, 0), south, east, r)
            a = value(route, (1, 0), south, east, r) - c
            b = value(route, (0, 1), south, east, r) - c
            planes.append((-a, -b, 1, c))
        for triple in combinations(planes, 3):
            point = intersection(triple)
            if point is None:
                continue
            x, y, v = point
            if not (0 <= x <= 1 and 0 <= y <= 1):
                continue
            if v != min(responses(route, (x, y), south, r)):
                continue
            if answer is None or v > answer[0]:
                answer = (v, (x, y), south)
    if answer is None:
        raise ArithmeticError("no upper-face vertex")
    return answer


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def check_01():
    # With x=2P(L|A), after reducing to y=d=1, the best scaled
    # surplus on [0,1] is 10x(1-x)/(4-3x). Check its global upper
    # certificate coefficient by coefficient in ascending powers.
    left = tuple(10 * den - 9 * num
                 for den, num in zip((4, -3, 0), (0, 10, -10)))
    require(left == (10 * 2**2, -10 * 2 * 2 * 3, 10 * 3**2),
            "01: square residual identity")
    south = {("*", "P"): F(1, 3), ("*", "D"): F(1)}
    scores = responses("01", (F(2, 3), F(0)), south)
    require(scores == tuple(F(n, 27) for n in (280, 600, 280, 600)),
            "01: mixed witness response vector")
    print("01 mixed witness", *(str(t) for t in scores), "min", min(scores))


def public_gap(opening, south, r=PRIOR):
    """Mass form; no posterior is evaluated at a zero-probability bid."""
    if type(r) is not F or not F(1, 2) <= r < 1:
        raise ValueError("certificate requires 1/2 <= r < 1")
    keys = tuple(product(BIDS, REPLIES))
    if (type(opening) not in (tuple, list) or len(opening) != 2 or
            type(south) is not dict or set(south) != set(keys)):
        raise ValueError("expected two North and four South probabilities")
    if not all(type(t) in (int, F) and 0 <= t <= 1
               for t in (r, *opening, *south.values())):
        raise ValueError("use exact integer or Fraction probabilities in [0,1]")
    achieved = min(responses("11", opening, south, r))
    best = max(min(responses("11", opening, rule, r))
               for rule in maps(keys, (0, 1)))
    a = r * (1 - opening[0])
    b = (1 - r) * (1 - opening[1])
    h = (1 - r) * opening[1]
    loss = 5 * (h + max(b - a, 0) + min(3 * max(a - b, 0), b))
    require(loss == 70 * r - 35 - best and best >= achieved, "gap identity")
    return achieved, loss, best - achieved


def main():
    # Independently specified witness vectors from the score sheet. An LP can
    # return a different optimal policy, so compare its value, not its tie-break.
    keys = tuple(product(BIDS, REPLIES))
    for route, opening, south, nums in (
        ("00", (1, 0), {("*", "P"): 1, ("*", "D"): 1}, (40, 80)),
        ("10", (1, 0), dict(zip(keys, (1, 1, 0, 1))), (50, 80)),
        ("11", (F(1, 2), 0), dict(zip(keys, (1, 1, 0, 0))), (35, 35, 35, 35)),
    ):
        require(responses(route, opening, south) == tuple(F(n, 3) for n in nums),
                route + ": response vector")
    for route, target in (("00", F(40, 3)), ("10", F(50, 3)), ("11", F(35, 3))):
        score, opening, south = optimal_with_pure_south(route)
        require(score == target, route + ": mixed opening optimum")
        print(route, "optimum", score, "P(H|A),P(H|B)", *map(str, opening))
        if route == "11":
            require(opening == (F(1, 2), 0), "11: opening mismatch")
            require(public_gap(opening, south) == (score, 0, 0), "11: optimizer")
    check_01()
    for opening in product((0, 1), repeat=2):
        south = dict.fromkeys(keys, 0)
        score, loss, continuation = public_gap(opening, south)
        require(score + continuation == 10 and loss == F(5, 3), "pure opening")
    print("11: all four deterministic openings give 10 with best continuation")
    print("Scope: exact scores in the specified auction only; no learning or card engine.")


if __name__ == "__main__":
    main()
