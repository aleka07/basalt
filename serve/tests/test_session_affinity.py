from __future__ import annotations

import unittest

from serve.tests import test_parallel


class SerialSessionAffinity(test_parallel.PickSlot):
    """New serial sessions spread across comparable idle slots instead of thrashing the most recent one."""

    def test_new_serial_sessions_keep_separate_slots(self):
        for same_head in (False, True):
            with self.subTest(same_head=same_head):
                e = self.engine(3)
                tick = 0
                for group in ("old", "new"):
                    for turn in range(4):
                        size = 14152 + 165 * turn
                        picks, reused = [], []
                        for branch in "ABC":
                            session = f"{group}-{branch}"
                            meet = [0] * e.batch
                            with e.slot_cv:
                                for b, owner in e.slot_owner.items():
                                    if owner == session:
                                        meet[b] = e.slot_held[b]
                                    elif same_head or owner.startswith(group):
                                        meet[b] = 3167
                                b = e.pick_slot(meet, size, session)
                                e.claim_slot(b, session)
                                tick += 1
                                e.slot_held[b], e.slot_used[b] = size, tick
                            picks.append(b)
                            reused.append(meet[b])
                        self.assertEqual(picks, [0, 1, 2], (group, turn))
                        if turn:
                            self.assertEqual(reused, [size - 165] * 3)

    def test_new_serial_session_can_take_an_older_comparable_history(self):
        e = self.engine(3)
        for b, owner in enumerate(("long", "old", "recent")):
            e.claim_slot(b, owner)
        e.slot_held, e.slot_used = [30000, 16000, 14000], [1, 2, 3]
        meet = [0, 0, 3167]
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 1)
        self.assertEqual(e.slot_owner, {0: "long", 1: "old", 2: "recent"})
        e.slot_held[1] = 17168    # the older histories exceed the permitted displacement
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 2)

    def test_new_serial_session_preserves_strong_matches_and_busy_policy(self):
        e = self.engine(3)
        for b, owner in enumerate(("old", "old", "recent")):
            e.claim_slot(b, owner)
        e.slot_held, e.slot_used = [30000, 16000, 14000], [1, 2, 3]
        meet = [0, 0, 3167]
        self.assertEqual(e.pick_slot(meet, 6000, "new"), 2)  # more than half the prompt
        self.assertEqual(e.pick_slot([0, 0, 7000], 14152, "new"), 2)  # half the held conversation
        self.assertEqual(e.pick_slot([0, 0, 14000], 14152, "new"), 2)
        self.assertEqual(e.pick_slot(meet, 14152, "new", turns={2}), 2)
        e.slot_cancelled = [False, False, True]
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 2)
        e.slot_cancelled[2] = False
        e.slot_busy[0] = True
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 2)


if __name__ == "__main__":
    unittest.main()
