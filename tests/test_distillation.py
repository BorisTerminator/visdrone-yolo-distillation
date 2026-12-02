import unittest

import torch

from scripts.train_student import distillation_loss


class DistillationTests(unittest.TestCase):
    def test_matching_predictions_have_zero_divergence(self):
        predictions = {"scores": torch.tensor([[[2.0]]]), "boxes": torch.zeros(1, 8, 1)}
        loss = distillation_loss(predictions, predictions, temperature=2, confidence=0.25)
        self.assertAlmostEqual(loss.item(), 0)

    def test_confident_teacher_transfers_gradient_to_student_only(self):
        student = {"scores": torch.tensor([[[-2.0, 10.0]]], requires_grad=True),
                   "boxes": torch.zeros(1, 8, 2, requires_grad=True)}
        teacher = {"scores": torch.tensor([[[3.0, -10.0]]], requires_grad=True),
                   "boxes": torch.arange(16.0).reshape(1, 8, 2).requires_grad_()}
        loss = distillation_loss(student, teacher, temperature=2, confidence=0.25)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertLess(student["scores"].grad[0, 0, 0].item(), 0)
        self.assertEqual(student["scores"].grad[0, 0, 1].item(), 0)
        self.assertIsNone(teacher["scores"].grad)
        self.assertIsNone(teacher["boxes"].grad)
