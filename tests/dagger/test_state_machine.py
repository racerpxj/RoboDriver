import unittest

from robodriver.core.dagger.state_machine import ControlState, Mode


class StateMachineTest(unittest.TestCase):
    def test_takeover_invalidates_inflight_generation(self):
        state = ControlState()
        state.transition(Mode.STARTING, Mode.POLICY_MIRROR)
        generation = state.generation
        self.assertTrue(state.may_execute_policy(generation))
        state.request_takeover()
        self.assertEqual(state.mode, Mode.TAKEOVER_PENDING)
        self.assertFalse(state.may_execute_policy(generation))


if __name__ == "__main__":
    unittest.main()
