"""Comprehensive unit and branch-coverage tests for sampled_softmax.py."""
from __future__ import annotations

import copy
import unittest

import numpy as np

from sampled_softmax import (
    CandidateBuilder,
    pr360_candidate_count,
    schedule_transitions,
)


class SampledSoftmaxScheduleTests(unittest.TestCase):
    def test_pr360_candidate_count_schedule_and_full_start(self):
        vocab = 32_768
        total = 10_000
        p0 = pr360_candidate_count(0, total, vocab, full_start_step=7000)
        self.assertGreater(p0, 0)
        self.assertLess(p0, vocab)
        prev = p0
        for step in range(0, 7000, 250):
            cur = pr360_candidate_count(step, total, vocab, full_start_step=7000)
            self.assertGreaterEqual(cur, prev)
            prev = cur
        self.assertEqual(pr360_candidate_count(7000, total, vocab, full_start_step=7000), 0)
        self.assertEqual(pr360_candidate_count(9999, total, vocab, full_start_step=7000), 0)
        p_late = pr360_candidate_count(9999, total, vocab, full_start_step=None)
        self.assertGreaterEqual(p_late, 0)

    def test_schedule_transitions_returns_ordered_entries(self):
        trans = schedule_transitions(18_310, 32_768, full_start_step=12_817)
        self.assertIsInstance(trans, list)
        self.assertGreater(len(trans), 0)
        steps = [step for step, _ in trans]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(trans[-1][1], 0)


class CandidateBuilderTests(unittest.TestCase):
    def test_init_validation_branches(self):
        with self.assertRaises(ValueError):
            CandidateBuilder(vocab_size=1)
        with self.assertRaises(ValueError):
            CandidateBuilder(vocab_size=100, negative_stride=10)

    def test_build_invariants_sorted_unique_and_exact_remap(self):
        vocab = 1024
        builder = CandidateBuilder(vocab_size=vocab, candidate_counts=(64, 128, 256), negative_stride=17)
        rng = np.random.default_rng(1337)
        targets = rng.integers(0, vocab, size=200, dtype=np.int64)

        cand, tgt_pos, actual_p = builder.build(128, targets)
        self.assertIsNotNone(cand)
        self.assertEqual(len(cand), actual_p)
        self.assertGreaterEqual(actual_p, 128)
        self.assertTrue(np.all(cand[:-1] < cand[1:]))
        self.assertTrue(np.array_equal(cand[tgt_pos], targets))

    def test_build_returns_none_when_requested_p_covers_vocab(self):
        builder = CandidateBuilder(vocab_size=256, candidate_counts=(64, 128), negative_stride=17)
        targets = np.arange(50, dtype=np.int64)
        cand, tgt_pos, actual_p = builder.build(256, targets)
        self.assertIsNone(cand)
        self.assertIsNone(tgt_pos)
        self.assertEqual(actual_p, 256)

    def test_build_expands_or_falls_back_when_unique_targets_exceed_requested_p(self):
        # Expands to next bucket (128) when unique targets (80) > requested (32)
        builder = CandidateBuilder(vocab_size=512, candidate_counts=(32, 64, 128), negative_stride=17)
        targets = np.arange(80, dtype=np.int64)
        cand, tgt_pos, actual_p = builder.build(32, targets)
        self.assertIsNotNone(cand)
        self.assertEqual(actual_p, 128)
        self.assertTrue(np.array_equal(cand[tgt_pos], targets))

        # Falls back to full softmax (None) when unique targets exceed max bucket
        targets_many = np.arange(200, dtype=np.int64)
        cand2, tgt_pos2, actual_p2 = builder.build(32, targets_many)
        self.assertIsNone(cand2)
        self.assertIsNone(tgt_pos2)
        self.assertEqual(actual_p2, 512)

    def test_state_dict_resume_bit_exact_determinism(self):
        vocab = 2048
        b1 = CandidateBuilder(vocab_size=vocab, candidate_counts=(64, 128), negative_stride=37)
        b2 = CandidateBuilder(vocab_size=vocab, candidate_counts=(64, 128), negative_stride=37)
        rng = np.random.default_rng(42)
        batches = [rng.integers(0, vocab, size=50, dtype=np.int64) for _ in range(6)]

        for t in batches[:3]:
            b1.build(128, t)
            b2.build(128, t)

        state = copy.deepcopy(b2.state_dict())
        b3 = CandidateBuilder(vocab_size=vocab, candidate_counts=(64, 128), negative_stride=37)
        b3.load_state_dict(state)

        for t in batches[3:]:
            c1, p1, n1 = b1.build(128, t)
            c3, p3, n3 = b3.build(128, t)
            self.assertEqual(n1, n3)
            self.assertTrue(np.array_equal(c1, c3))
            self.assertTrue(np.array_equal(p1, p3))


if __name__ == "__main__":
    unittest.main()
