#!/usr/bin/env python3
"""Closed route over the lane graph as a waypoint file (.csv) of wayp_plan_tools.

  generate_route.py --via 44 603 100642 100871 860 4059 --start -38.5 -210.4 --out config/nissan_route.csv

The route leads through the lanelets --via in this order and back to the first one; it begins
at the waypoint nearest to --start. Speed: --speed-factor x speed limit, slower in curves.
"""
import argparse
import math
import os

import numpy as np

from traffic_graph import Graph


def main():
    config = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lanes', default=os.path.join(config, 'traffic_lanes.json'))
    p.add_argument('--via', type=int, nargs='+', default=[44, 603, 100642, 100871, 860, 4059])
    p.add_argument('--start', type=float, nargs=2, default=(-38.53, -210.44), metavar=('X', 'Y'))
    p.add_argument('--step', type=float, default=1.5, help='distance of the waypoints [m]')
    p.add_argument('--speed-factor', type=float, default=0.8)
    p.add_argument('--lateral', type=float, default=1.5, help='lateral acceleration in curves [m/s2]')
    p.add_argument('--out', default=os.path.join(config, 'nissan_route.csv'))
    args = p.parse_args()

    graph = Graph(args.lanes, 'all')
    route = [i for a, b in zip(args.via, args.via[1:] + args.via[:1]) for i in graph.way(a, b)]
    P = np.vstack([graph.lanes[i].P[:-1] for i in route])
    V = np.concatenate([np.full(len(graph.lanes[i].P) - 1, graph.lanes[i].limit) for i in route]) * args.speed_factor
    k = int(np.argmin(np.hypot(*(P[:, :2] - args.start).T)))
    P, V = np.roll(P, -k, axis=0), np.roll(V, -k)

    # even steps around the loop, corners between the lanelets slightly rounded
    Q = np.vstack([P, P[:1]])
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1))]
    n = int(round(S[-1] / args.step))
    s = np.arange(n) * S[-1] / n
    W = np.c_[[np.interp(s, S, Q[:, c]) for c in range(3)]].T
    for _ in range(2):
        W = (np.roll(W, 1, axis=0) + 2 * W + np.roll(W, -1, axis=0)) / 4
    ds = S[-1] / n
    d = np.roll(W, -1, axis=0) - np.roll(W, 1, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    bend = np.abs((np.roll(yaw, -1) - np.roll(yaw, 1) + np.pi) % (2 * np.pi) - np.pi) / (2 * ds)
    v = np.minimum(V[np.searchsorted(S, s, side='right').clip(1, len(V)) - 1], np.sqrt(args.lateral / np.maximum(bend, 1e-3)))
    for _ in range(2):                                  # twice around: the loop is closed
        for i in range(n - 1, -1, -1):
            v[i] = min(v[i], math.sqrt(v[(i + 1) % n] ** 2 + 2 * 1.0 * ds))
        for i in range(n):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * 1.2 * ds))
    with open(args.out, 'w') as fh:
        fh.write('x,y,z,yaw,mps,change_flag\n')
        for (x, y, z), h, u in zip(W, yaw, v):
            fh.write(f'{x:.2f},{y:.2f},{z:.2f},{h:.3f},{u:.1f},0\n')
    print(f'{len(route)} lanelets, {S[-1]:.0f} m, {n} waypoints, {v.min():.1f}-{v.max():.1f} m/s, '
          f'about {ds * (1 / v).sum():.0f} s -> {args.out}')


if __name__ == '__main__':
    main()
