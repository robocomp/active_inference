#!/usr/bin/env python3
"""Fable step 1 close-out scene (2026-12-20): the two 12-20 failure scenes, scripted, in the ORIGINAL furnished living world.

    step1_scene.py          teleport to the 12-20 tour's start, stare at the sofa, look at the radiator (where bed_30/31 were born),
                            back to the sofa. Needs the bridge up and the controller STOPPED (no agent drives).

Go criterion (verdict §7 step 1): the sofa kept (one node, never deleted while looked at), the phantom bed removed; judged on the
tracker tapes this run writes (tracker_replay re-decides every removal since c7742f7d).
Points (room frame of the living room, the 12-20 tour; world = room + (-4.2535, +4.628), tools/stage_a prep note):
    robot start  room (2.41, -1.99)  -> the tour's start, world (-1.9, 2.6)
    sofa         room (0.71, -2.80)  -> world (-3.54, 1.83)   (Webots ground truth, 12-20)
    radiator     room (1.87, -4.48)  -> world (-2.38, 0.15)   (bed_31's birth, bed_phantom_events.csv)
"""
import math, sys, time

from maneuvers import Bot

START = (-1.9, 2.6)
SOFA = (-3.54, 1.83)
RADIATOR = (-2.38, 0.15)


def main():
    bot = Bot('sofa')   # the ground-truth file only names the object; this scene never moves it
    h0 = math.atan2(SOFA[1] - START[1], SOFA[0] - START[0])
    steps = [('mark', 'step1: teleport to the tour start, facing the sofa'), ('tp', START[0], START[1], h0), ('wait', 5.0),
             ('mark', 'step1: stare at the sofa 60 s'), ('wait', 60.0),
             ('mark', 'step1: turn to the radiator'), ('turn_to', RADIATOR[0], RADIATOR[1]),
             ('mark', 'step1: stare at the radiator 90 s'), ('wait', 90.0),
             ('mark', 'step1: turn back to the sofa'), ('turn_to', SOFA[0], SOFA[1]),
             ('mark', 'step1: stare at the sofa 30 s'), ('wait', 30.0), ('mark', 'step1: done')]
    bot.run(steps)


if __name__ == '__main__':
    sys.exit(main())
