
import logging
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

# Project paths
ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = ROOT / "models"

# Make the models directory importable
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.fight_resnet_lstm import FightResNetLSTM

from app.config import settings

logger = logging.getLogger(__name__)


class FightViolenceDetector:
    """
    Video-based physical violence detector using the fine-tuned
    ResNet18 + BiLSTM model.

    The model receives a rolling sequence of 16 frames.
    """

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.sequence_length = 16
        self.image_size = 128

        self.frame_buffer = deque(maxlen=self.sequence_length)

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=torch.float32
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=torch.float32
        ).view(1, 3, 1, 1)

        self.checkpoint_path = (
            MODELS_DIR / "fight_resnet_lstm_finetuned.pth"
        )

        self.model = FightResNetLSTM().to(self.device)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Fine-tuned fight checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.frame_count = 0

        logger.info(
            "Fine-tuned ResNet18-LSTM loaded successfully. "
            "Device: %s | Checkpoint epoch: %s",
            self.device,
            checkpoint.get("epoch")
        )

        if self.device.type == "cuda":
            logger.info(
                "Fight detector GPU: %s",
                torch.cuda.get_device_name(0)
            )

    
    def _preprocess_frame(self, frame: np.ndarray):
        """
        Match training and testing preprocessing:
        BGR -> RGB -> 128x128 -> [0,1] -> ImageNet normalization.
        """

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(
            rgb,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA
        )

        tensor = torch.from_numpy(
            resized.copy()
        ).permute(2, 0, 1).float() / 255.0

        tensor = (
            tensor - self.mean.squeeze(0)
        ) / self.std.squeeze(0)

        return tensor

    def process(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:

        threats = []

        if frame is None or frame.size == 0:
            return threats

        try:
            # Add the current frame exactly once.
            frame_tensor = self._preprocess_frame(frame)
            self.frame_buffer.append(frame_tensor)

            self.frame_count += 1

            # Wait until a complete 16-frame sequence is available.
            if len(self.frame_buffer) < self.sequence_length:
                return threats

            # Build the temporal input.
            sequence = torch.stack(
                list(self.frame_buffer),
                dim=0
            ).unsqueeze(0).to(self.device)

            # Run ResNet18-LSTM inference.
            with torch.inference_mode():

                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=(self.device.type == "cuda")
                ):
                    logits = self.model(sequence)
                    probabilities = torch.softmax(
                        logits,
                        dim=1
                    )

                violence_probability = float(
                    probabilities[0, 1].item()
                )

            threshold = settings.FIGHT_CONFIDENCE_THRESHOLD

            if violence_probability >= threshold:

                # Collect detected people to provide context.
                persons = [
                    detection
                    for detection in detections
                    if detection.get("class_name") == "person"
                ]

                person_ids = [
                    detection.get("track_id")
                    for detection in persons
                    if detection.get("track_id") is not None
                ]

                person_boxes = [
                    detection.get("bbox")
                    for detection in persons
                    if detection.get("bbox") is not None
                ]

                threat = {
                    "threat_type": "FIGHT_VIOLENCE",
                    "confidence": round(
                        violence_probability,
                        3
                    ),
                    "description": (
                        "Possible physical violence detected "
                        "by the ResNet18-LSTM video classifier"
                    ),
                    "track_id": (
                        person_ids[0]
                        if person_ids else None
                    ),
                    "track_ids": person_ids,
                    "bbox": (
                        person_boxes[0]
                        if person_boxes else None
                    ),
                    "person_boxes": person_boxes,
                    "motion_energy": None
                }

                threats.append(threat)

        except Exception as exc:
            logger.exception(
                "Fight detection error: %s",
                exc
            )

        return threats
