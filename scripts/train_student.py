"""Train a YOLO11 student with soft classification and box targets."""

import argparse
from functools import partial
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from ultralytics import YOLO


def distillation_loss(student, teacher, temperature, confidence):
    student_scores = student["scores"].float()
    teacher_scores = teacher["scores"].detach().float()
    student_boxes = student["boxes"].float()
    teacher_boxes = teacher["boxes"].detach().float()
    if student_scores.shape != teacher_scores.shape or student_boxes.shape != teacher_boxes.shape:
        raise ValueError("Teacher and student must agree on classes, grids and DFL bins")

    selected = teacher_scores.sigmoid().amax(dim=1) >= confidence
    soft_scores = (teacher_scores / temperature).sigmoid()
    class_ce = F.binary_cross_entropy_with_logits(student_scores / temperature, soft_scores, reduction="none")
    teacher_ce = F.binary_cross_entropy_with_logits(teacher_scores / temperature, soft_scores, reduction="none")
    class_kl = (class_ce - teacher_ce).mean(dim=1)

    batch_size, channels, cells = student_boxes.shape
    student_dfl = student_boxes.reshape(batch_size, 4, channels // 4, cells) / temperature
    teacher_dfl = teacher_boxes.reshape(batch_size, 4, channels // 4, cells) / temperature
    box_kl = F.kl_div(student_dfl.log_softmax(dim=2), teacher_dfl.softmax(dim=2),
                     reduction="none").sum(dim=2).mean(dim=1)
    return ((class_kl + box_kl) * selected).sum() / selected.sum().clamp_min(1) * temperature ** 2


class DistillationCriterion:
    def __init__(self, supervised, teacher, temperature, confidence, weight):
        self.supervised = supervised
        self.teacher = teacher
        self.temperature = temperature
        self.confidence = confidence
        self.weight = weight

    def __call__(self, predictions, batch):
        loss, items = self.supervised(predictions, batch)
        with torch.no_grad():
            _, targets = self.teacher(batch["img"])
        soft_loss = self.weight * distillation_loss(predictions, targets, self.temperature, self.confidence)
        # Ultralytics 8.4.65 uses [box, cls, DFL] and scales the optimized loss by batch size.
        soft_items = torch.stack((torch.zeros_like(soft_loss), soft_loss, torch.zeros_like(soft_loss)))
        return loss + soft_items * batch["img"].shape[0], items + soft_items.detach()


def attach_distillation(trainer, teacher_path, temperature, confidence, weight):
    teacher = YOLO(str(teacher_path)).model.to(trainer.device).float().eval().requires_grad_(False)
    if teacher.names != trainer.data["names"]:
        raise ValueError("Teacher classes and their order must match the dataset YAML")
    if teacher.end2end or trainer.model.end2end or not torch.equal(teacher.stride, trainer.model.stride):
        raise ValueError("Use non-end-to-end detection checkpoints with identical strides")

    # This callback runs after the EMA model is created. The teacher never enters its checkpoint.
    trainer.model.criterion = DistillationCriterion(trainer.model.init_criterion(), teacher,
                                                    temperature, confidence, weight)
    (trainer.save_dir / "distillation.json").write_text(json.dumps({
        "teacher": str(teacher_path.resolve()), "temperature": temperature,
        "confidence": confidence, "weight": weight,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("build/sg2002/kd"))
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--weight", type=float, default=1.0)
    args = parser.parse_args()
    for path in (args.teacher, args.student, args.data):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if args.size < 32 or args.size % 32 or args.epochs < 1 or args.batch < 1:
        parser.error("--size must be a positive multiple of 32; --epochs and --batch must be positive")
    if not (0 < args.temperature < float("inf") and 0 < args.confidence <= 1
            and 0 < args.weight < float("inf")):
        parser.error("Expected positive finite temperature/weight and confidence in (0, 1]")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("Use cpu or a single CUDA device index")

    student = YOLO(str(args.student))
    student.add_callback("on_pretrain_routine_end", partial(attach_distillation,
                         teacher_path=args.teacher, temperature=args.temperature,
                         confidence=args.confidence, weight=args.weight))
    student.train(data=str(args.data.resolve()), imgsz=args.size, epochs=args.epochs,
                  batch=args.batch, device=args.device, seed=args.seed, workers=0,
                  project=str(args.output.parent.resolve()), name=args.output.name,
                  amp=False, plots=False)


if __name__ == "__main__":
    main()
