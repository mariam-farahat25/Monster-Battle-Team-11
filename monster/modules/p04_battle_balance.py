"""
modules/p04_battle_balance.py - Monster Stats & Monte Carlo Balance (Student 4)
===============================================================================
Defines monster factory helpers, shared combat damage math, and a standalone
1,000-battle Monte Carlo simulation verifying that no monster wins more than
70% of matches.

Run standalone:
    python -m modules.p04_battle_balance
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import config
from config import MonsterInstance, TrackedObject


def create_monster(
    species_key: str,
    player_id: int,
    is_rare: bool = False,
    is_evolved: bool = False,
    track_id: int = -1,
    bbox: config.BBox = (0, 0, 0, 0),
) -> MonsterInstance:
    """Instantiate a `MonsterInstance` from `config.MONSTER_STATS`."""
    base = config.MONSTER_STATS.get(species_key, config.MONSTER_STATS["cup"])
    mult = 1.0
    if is_rare:
        mult *= config.RARE_STAT_MULTIPLIER
    if is_evolved:
        mult *= config.EVOLUTION_STAT_MULTIPLIER

    max_hp = int(round(int(base["max_hp"]) * mult))
    attack = int(round(int(base["attack"]) * mult))
    defense = int(round(int(base["defense"]) * mult))
    speed = int(round(int(base["speed"]) * mult))

    name = str(base["evolved_name"] if is_evolved else base["name"])
    if is_rare:
        name = f"Shiny {name}"

    return MonsterInstance(
        player_id=player_id,
        species_key=species_key,
        display_name=name,
        element=str(base["element"]),
        max_hp=max_hp,
        hp=max_hp,
        attack=attack,
        defense=defense,
        speed=speed,
        is_rare=is_rare,
        is_evolved=is_evolved,
        is_guarding=False,
        track_id=track_id,
        bbox=bbox,
    )


def build_monster_from_track(track: TrackedObject) -> MonsterInstance:
    """Convert a `TrackedObject` into a ready-to-battle `MonsterInstance`."""
    return create_monster(
        species_key=track.class_name,
        player_id=track.player_id,
        is_rare=track.is_rare,
        is_evolved=track.is_evolved,
        track_id=track.track_id,
        bbox=track.bbox,
    )


def calculate_damage(
    attacker: MonsterInstance,
    defender: MonsterInstance,
    rng: random.Random | None = None,
) -> Tuple[int, bool, float]:
    """
    Compute turn damage with element advantage, defense mitigation, guard
    reduction, and critical hit chance.

    Returns:
        (damage_dealt, is_crit, element_multiplier)
    """
    r = rng or random
    elem_mult = config.ELEMENT_ADVANTAGE.get((attacker.element, defender.element), 1.0)
    is_crit = r.random() < config.CRIT_CHANCE
    crit_mult = config.CRIT_MULTIPLIER if is_crit else 1.0

    # Variance +/- 12%
    variance = r.uniform(0.88, 1.12)
    raw = (attacker.attack * elem_mult * crit_mult * variance) - (defender.defense * 0.45)
    dmg = max(5, int(round(raw)))

    if defender.is_guarding:
        dmg = max(2, int(round(dmg * (1.0 - config.GUARD_DAMAGE_REDUCTION))))

    return dmg, is_crit, elem_mult


def _simulate_single_battle(
    species_a: str, species_b: str, rng: random.Random
) -> str:
    """Simulate one full turn-based battle and return winning species_key."""
    m1 = create_monster(species_a, player_id=1)
    m2 = create_monster(species_b, player_id=2)

    # Higher speed goes first; tie-break randomly
    if m1.speed > m2.speed:
        turn = 1
    elif m2.speed > m1.speed:
        turn = 2
    else:
        turn = rng.choice([1, 2])

    for _ in range(100):  # Safety cap against infinite stalemates
        actor, target = (m1, m2) if turn == 1 else (m2, m1)
        actor.is_guarding = False

        # Simple balanced AI policy: Attack 65%, Guard 15%, Heal 20% (if injured)
        roll = rng.random()
        if actor.hp < actor.max_hp * 0.45 and roll < 0.25:
            heal_amt = max(8, int(round(actor.max_hp * config.HEAL_FRACTION_OF_MAX_HP)))
            actor.hp = min(actor.max_hp, actor.hp + heal_amt)
        elif roll < 0.15:
            actor.is_guarding = True
        else:
            dmg, _, _ = calculate_damage(actor, target, rng)
            target.hp = max(0, target.hp - dmg)

        if target.hp <= 0:
            return actor.species_key
        turn = 2 if turn == 1 else 1

    # Tie-breaker by remaining HP percentage
    return m1.species_key if (m1.hp / m1.max_hp) >= (m2.hp / m2.max_hp) else m2.species_key


def run_monte_carlo_balance_test(
    num_battles: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """
    Run `num_battles` simulated matches across all monster species and return
    each species' win rate percentage [0.0 .. 100.0].
    """
    rng = random.Random(seed)
    species_list: List[str] = list(config.MONSTER_STATS.keys())
    wins: Dict[str, int] = {s: 0 for s in species_list}
    games: Dict[str, int] = {s: 0 for s in species_list}

    for _ in range(num_battles):
        s1, s2 = rng.sample(species_list, 2)
        winner = _simulate_single_battle(s1, s2, rng)
        games[s1] += 1
        games[s2] += 1
        wins[winner] += 1

    win_rates: Dict[str, float] = {}
    for s in species_list:
        win_rates[s] = (wins[s] / games[s] * 100.0) if games[s] > 0 else 0.0
    return win_rates


if __name__ == "__main__":
    NUM_SIMS = 1000
    rates = run_monte_carlo_balance_test(num_battles=NUM_SIMS, seed=42)
    print(f"=== Monster Battle Balance Report ({NUM_SIMS} Monte Carlo Battles) ===")
    all_balanced = True
    for species, rate in sorted(rates.items(), key=lambda kv: kv[1], reverse=True):
        name = config.MONSTER_STATS[species]["name"]
        status = "PASS" if rate <= 70.0 else "FAIL (>70%)"
        if rate > 70.0:
            all_balanced = False
        print(f"  {species:12s} ({name:12s}): {rate:5.2f}% win rate  [{status}]")
    print("Overall Balance Check:", "PASS (All <= 70%)" if all_balanced else "FAIL")
