from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from schema.game_state import ResourceType
from self_play import SelfPlay, learned_model, play_goal, position, practice


class SelfPlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = practice()

    def city(self, food, wood, level=2):
        game = SelfPlay(self.model, 3)
        game.sim.resources[ResourceType.FOOD].available = food
        game.sim.resources[ResourceType.WOOD].available = wood
        game.sim.city_level = level
        game.sim.troops_trained = 0
        return game

    def test_swapping_only_the_short_resource_changes_the_generated_goal(self):
        for food, wood, metric in ((3000, 27000, "food"), (27000, 3000, "wood")):
            game = self.city(food, wood)
            goal, _ = game.select()
            self.assertEqual(goal.metric, metric)
            self.assertEqual(goal.target - getattr(position(game.sim), metric), 5000)
            self.assertGreater(goal.trials, 0)

    def test_learned_prerequisite_changes_the_order_of_a_plan(self):
        game = self.city(32000, 28000)
        goal, _ = game.select()
        self.assertEqual((goal.command, goal.follow_up), ("upgrade", "train"))
        game.sim.city_level = 3
        self.assertEqual(game.select()[0].command, "train")

    def test_passive_income_is_excluded_and_the_last_observation_survives_close(self):
        game = self.city(3000, 27000)
        goal, action = game.select()
        observations = []
        stream = play_goal(game.sim, goal, action, observe=lambda *item: observations.append(item))
        for turn in stream:
            if turn.progress == 1:
                stream.close()
                break
        self.assertEqual(len(observations), 1)
        before, name, after, waited = observations[0]
        self.assertGreater(after.wood, before.wood)
        self.assertEqual(after.wood, waited.wood)
        self.assertEqual(after.food - waited.food, 5000)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "memory.json"
            self.assertEqual(learned_model(path).rows, self.model.rows)
            updated = learned_model(path, experience=(before, name, after, waited))
            key = updated.key(before.city, name)
            self.assertEqual(updated.rows[key]["count"], self.model.rows[key]["count"] + 1)
            self.assertEqual(learned_model(path).rows, updated.rows)
