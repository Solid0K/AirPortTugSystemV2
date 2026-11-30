# Automated Airport Baggage Sorting Tug — Goal-Based Agent

Two versions are included:

| File | What it is |
|---|---|
| `baggage_tug_agent.py` | **v1** – single goal-based tug, A* routing, replans on blocked tunnels |
| `baggage_tug_v2.py` | **v2** – innovative fleet: learning, deadline-aware tours, traffic rules, baseline comparison, plots |

Run: `python baggage_tug_v2.py` (Colab: `main()` or `compare(20)`). Needs Python 3.8+; matplotlib is optional (plots only).

## Task environment (PEAS)
- **Performance:** bags at the correct gate, on time (weighted by priority), low distance/energy, no strandings, no collisions
- **Environment:** single-lane tunnel graph, hub, charging bay (2 slots), gates; bags arriving over time with flight cut-offs; hidden accident-prone tunnels
- **Actuators:** move, load, unload, re-scan, charge, wait
- **Sensors:** tag scanner (with confidence), position, battery, adjacent-tunnel sensing, tunnel occupancy, fleet messages
- **Properties:** partially observable, multi-agent (cooperative), stochastic, dynamic, sequential

## Agent formulation
Percept → update beliefs → **formulate goal** → plan (A*) → act, repeated every tick.

Goal priority: (1) energy safety, (2) deliver cargo in the best deadline-aware gate order, (3) pick up bags, (4) opportunistic charging.
Path cost = expected travel time + learned blockage risk + congestion.

## Innovations in v2
1. **Fleet with V2V belief sharing** – every tug's sensing improves everyone's map.
2. **Online risk learning** – blockage hazard per tunnel estimated from observed episodes / exposure time; routes minimise *expected* cost (see the true vs learned heat-maps in `baggage_tug_map.png`).
3. **Deadline-aware tours** – tries all gate orders (≤3 gates) and minimises travel time + weighted lateness.
4. **Smart batching** – loads by urgency/slack and by how cheaply a bag fits into the tour (not FIFO).
5. **Noisy tag scanning** – low-confidence reads re-scanned; gate scanner catches the rest and the tug re-routes.
6. **Traffic rules** – no head-on entry in single-lane tunnels, max 2 tugs per direction, congestion priced into routes (deadlock-free: tugs inside tunnels always finish).
7. **Energy awareness** – a tour starts only if the tug can finish it and still reach the charger; limited charger slots.
8. **Controlled experiment** – naive vs smart policy on identical bags, scans and blockage timelines.

## Measured results (20 scenarios, 30 bags, 3 tugs; mean)
| metric | naive | smart |
|---|---|---|
| on-time bags | 66.8% | 78.5% |
| avg lateness (min) | 11.4 | 4.0 |
| weighted lateness | 404 | 126 |
| makespan (min) | 153 | 136 |
| distance | 381 | 344 |
| misdeliveries | 3.4 | 0.1 |
| tug strandings | 1.8 | 0.1 |

All runs (40 seeds × 1/3/4 tugs × both policies) completed with every bag delivered.

## Ideas to extend
Animated GIF of the fleet, one-way tunnel scheduling with reservation tables, reinforcement learning for the loading policy, real flight-delay feeds.
