import unittest

from graybox import ENTRY_TICK, Box, Section, SECTIONS, Smoke, replay


class GrayboxTests(unittest.TestCase):
    def test_clear_lane_is_seen_before_the_scout_reaches_entry(self):
        frames = replay(SECTIONS["clear"])
        first = next(frame.tick for frame in frames if frame.occlusion == "clear")
        self.assertEqual(first, 5)
        self.assertLess(first, ENTRY_TICK)

    def test_wall_blocks_the_same_route_without_a_sighting(self):
        frames = replay(SECTIONS["wall"])
        self.assertEqual([frame.scout for frame in frames], [
            frame.scout for frame in replay(SECTIONS["clear"])
        ])
        self.assertTrue(all(frame.last_seen is None for frame in frames))

    def test_smoke_blocks_until_expiry_and_preserves_earlier_sightings(self):
        frames = replay(SECTIONS["smoke"])
        self.assertEqual(frames[ENTRY_TICK].occlusion, "smoke")
        self.assertIsNone(frames[ENTRY_TICK].last_seen)
        self.assertEqual(frames[10].last_seen, 10)

        late_smoke = Section(SECTIONS["clear"].walls, (Smoke((5, 0, 2.1), 1.5, 7, 10),))
        frames = replay(late_smoke)
        self.assertEqual(frames[7].occlusion, "smoke")
        self.assertEqual(frames[7].last_seen, 6)

    def test_wall_beyond_target_and_wall_below_eye_line_do_not_block(self):
        start, end = (0, 0, 1), (4, 0, 1)
        high_wall = Box((2, -1, 0), (3, 1, 4))
        low_wall = Box((2, -1, 0), (3, 1, 2))
        beyond = Box((5, -1, 0), (6, 1, 4))
        self.assertEqual(Section((high_wall,)).sightline(start, end, 0), "wall")
        self.assertEqual(Section((low_wall, beyond)).sightline(start, end, 0), "clear")


if __name__ == "__main__":
    unittest.main()
