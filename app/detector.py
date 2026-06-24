from __future__ import annotations

import base64
import csv
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


PPE_CLASSES = {0: "apron", 1: "gloves", 2: "hairnet", 3: "mask"}
REQUIRED_PPE = set(PPE_CLASSES.values())


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def center_inside(inner_box: Tuple[int, int, int, int], outer_box: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def bgr_to_data_uri(frame_bgr: np.ndarray, quality: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode frame")
    encoded = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


@dataclass
class Detection:
    box: Tuple[int, int, int, int]
    cls_id: int
    label: str
    conf: float
    track_id: Optional[int] = None


class PPEDetector:
    """Two-model PPE monitoring pipeline.

    Model 1: custom PPE model with class dictionary
        {0: apron, 1: gloves, 2: hairnet, 3: mask}

    Model 2: pretrained/custom person-phone model.
        Default assumes COCO ids: person=0, cell phone=67.

    Violation rule:
        Any required PPE class missing inside a person box = violation.
        Any cell phone inside a person box = violation.
        Violation is logged only after it persists for `confirm_frames` frames.
    """

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.models_dir = base_dir / "models"
        self.evidence_dir = base_dir / "evidence" / "screenshots"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        self.ppe_model_path = Path(os.getenv("PPE_MODEL_PATH", str(self.models_dir / "ppe_best.pt")))
        self.person_phone_model_path = os.getenv("PERSON_PHONE_MODEL_PATH", "yolo11n.pt")
        self.person_class_id = int(os.getenv("PERSON_CLASS_ID", "0"))
        self.phone_class_id = int(os.getenv("PHONE_CLASS_ID", "67"))
        self.ppe_conf = float(os.getenv("PPE_CONF", "0.30"))
        self.person_conf = float(os.getenv("PERSON_CONF", "0.20"))
        self.inference_imgsz = int(os.getenv("INFERENCE_IMGSZ", "640"))
        self.yolo_iou = float(os.getenv("YOLO_IOU", "0.45"))
        self.confirm_frames = int(os.getenv("CONFIRM_FRAMES", "10"))
        self.max_evidence_per_session = int(os.getenv("MAX_EVIDENCE_PER_SESSION", "10"))

        self.ppe_model = None
        self.person_phone_model = None
        self.model_errors: List[str] = []
        self.loaded = False

        self.violation_counters: Dict[str, int] = {}
        self.logged_signatures: set[str] = set()
        self.evidence_count = 0
        self.frame_index = 0
        self.logs: List[Dict[str, str]] = []
        self.last_stats: Dict[str, Any] = self.empty_stats()
        self.session_token = datetime.now().strftime("%Y%m%d_%H%M%S")

        self._load_models()

    def empty_stats(self) -> Dict[str, Any]:
        return {
            "people": 0,
            "compliant": 0,
            "active_violations": 0,
            "phone_violations": 0,
            "ppe_violations": 0,
            "violation_types": {"No apron": 0, "No gloves": 0, "No hairnet": 0, "No mask": 0, "Phone": 0},
            "model_loaded": False,
            "model_errors": [],
        }

    def _load_models(self) -> None:
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover
            self.model_errors.append(f"Ultralytics import failed: {exc}")
            self.last_stats["model_errors"] = self.model_errors
            return

        try:
            if not self.ppe_model_path.exists():
                self.model_errors.append(f"PPE model not found: {self.ppe_model_path}")
            else:
                self.ppe_model = YOLO(str(self.ppe_model_path))
        except Exception as exc:
            self.model_errors.append(f"PPE model load failed: {exc}")

        try:
            self.person_phone_model = YOLO(str(self.person_phone_model_path))
        except Exception as exc:
            self.model_errors.append(f"Person/phone model load failed: {exc}")

        self.loaded = self.ppe_model is not None and self.person_phone_model is not None
        self.last_stats["model_loaded"] = self.loaded
        self.last_stats["model_errors"] = self.model_errors

    def reset_session(self) -> None:
        self.violation_counters.clear()
        self.logged_signatures.clear()
        self.evidence_count = 0
        self.frame_index = 0
        self.logs.clear()
        self.last_stats = self.empty_stats()
        self.last_stats["model_loaded"] = self.loaded
        self.last_stats["model_errors"] = self.model_errors
        self.session_token = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _extract_ppe(self, frame: np.ndarray) -> List[Detection]:
        detections: List[Detection] = []
        if self.ppe_model is None:
            return detections
        results = self.ppe_model.predict(
            frame,
            conf=self.ppe_conf,
            iou=self.yolo_iou,
            imgsz=self.inference_imgsz,
            verbose=False,
        )
        if not results:
            return detections
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return detections
        for box in boxes:
            cls_id = int(box.cls[0])
            label = PPE_CLASSES.get(cls_id, f"class_{cls_id}")
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(Detection((x1, y1, x2, y2), cls_id, label, conf))
        return detections

    def _extract_people_and_phone(self, frame: np.ndarray) -> Tuple[List[Detection], List[Detection]]:
        people: List[Detection] = []
        phones: List[Detection] = []
        if self.person_phone_model is None:
            return people, phones

        try:
            results = self.person_phone_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[self.person_class_id, self.phone_class_id],
                conf=self.person_conf,
                iou=self.yolo_iou,
                imgsz=self.inference_imgsz,
                verbose=False,
            )
        except Exception:
            # Fallback if ByteTrack is unavailable for any reason.
            results = self.person_phone_model.predict(
                frame,
                classes=[self.person_class_id, self.phone_class_id],
                conf=self.person_conf,
                iou=self.yolo_iou,
                imgsz=self.inference_imgsz,
                verbose=False,
            )

        if not results:
            return people, phones
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return people, phones

        for idx, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            track_id = None
            if hasattr(boxes, "id") and boxes.id is not None and len(boxes.id) > idx:
                try:
                    track_id = int(boxes.id[idx].item())
                except Exception:
                    track_id = None
            if cls_id == self.person_class_id:
                people.append(Detection((x1, y1, x2, y2), cls_id, "person", conf, track_id))
            elif cls_id == self.phone_class_id:
                phones.append(Detection((x1, y1, x2, y2), cls_id, "cell phone", conf, track_id))
        return people, phones

    def _track_key(self, person: Detection) -> str:
        if person.track_id is not None:
            return f"worker_{person.track_id}"
        x1, y1, x2, y2 = person.box
        return f"worker_temp_{round((x1+x2)/80)}_{round((y1+y2)/80)}"

    def _save_evidence(self, frame: np.ndarray, worker_key: str, violation_text: str) -> str:
        if self.evidence_count >= self.max_evidence_per_session:
            return ""
        safe_text = violation_text.lower().replace(" ", "_").replace(",", "").replace("/", "_")[:50]
        filename = f"{self.session_token}_{self.frame_index:06d}_{worker_key}_{safe_text}.jpg"
        path = self.evidence_dir / filename
        cv2.imwrite(str(path), frame)
        self.evidence_count += 1
        return f"/evidence/screenshots/{filename}"

    def _log_violation(self, camera: str, worker_key: str, violation_text: str, evidence_url: str) -> None:
        self.logs.insert(0, {
            "time": _now_stamp(),
            "camera": camera,
            "worker_id": worker_key.replace("worker_", ""),
            "violation_type": violation_text,
            "evidence": evidence_url,
        })
        self.logs = self.logs[:300]

    def process_frame(self, frame_bgr: np.ndarray, camera: str = "CAM 1", save_evidence: bool = True, single_image: bool = False) -> Dict[str, Any]:
        self.frame_index += 1
        annotated = frame_bgr.copy()

        ppe_dets = self._extract_ppe(frame_bgr)
        people, phones = self._extract_people_and_phone(frame_bgr)

        stats = self.empty_stats()
        stats["model_loaded"] = self.loaded
        stats["model_errors"] = self.model_errors
        stats["people"] = len(people)

        frame_violations: List[Dict[str, Any]] = []

        # Draw PPE and phone detections first.
        for det in ppe_dets:
            x1, y1, x2, y2 = det.box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (72, 178, 99), 2)
            cv2.putText(annotated, det.label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (72, 235, 140), 2)

        for phone in phones:
            x1, y1, x2, y2 = phone.box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (20, 20, 235), 2)
            cv2.putText(annotated, "cell phone", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 255), 2)

        for i, person in enumerate(people, start=1):
            worker_key = self._track_key(person)
            display_id = person.track_id if person.track_id is not None else i
            p_box = person.box

            present = set()
            for ppe in ppe_dets:
                if center_inside(ppe.box, p_box) or box_iou(ppe.box, p_box) > 0.02:
                    present.add(ppe.label)

            missing = sorted(REQUIRED_PPE - present)
            phone_inside = any(center_inside(phone.box, p_box) or box_iou(phone.box, p_box) > 0.03 for phone in phones)

            raw_items = [f"No {item}" for item in missing]
            if phone_inside:
                raw_items.append("Phone")

            raw_violation = len(raw_items) > 0

            if raw_violation:
                self.violation_counters[worker_key] = self.violation_counters.get(worker_key, 0) + 1
            else:
                self.violation_counters[worker_key] = 0

            confirmed = raw_violation and (single_image or self.violation_counters[worker_key] >= self.confirm_frames)
            pending = raw_violation and not confirmed

            for item in raw_items:
                if item in stats["violation_types"]:
                    stats["violation_types"][item] += 1
                if item == "Phone":
                    stats["phone_violations"] += 1
                elif item.startswith("No "):
                    stats["ppe_violations"] += 1

            if confirmed:
                stats["active_violations"] += 1
            else:
                if not raw_violation:
                    stats["compliant"] += 1

            x1, y1, x2, y2 = p_box
            if confirmed:
                color = (30, 30, 230)  # red
                label = f"ID {display_id} | VIOLATION: {', '.join(raw_items)}"
            elif pending:
                color = (0, 190, 255)  # amber
                label = f"ID {display_id} | checking {self.violation_counters[worker_key]}/{self.confirm_frames}"
            else:
                color = (55, 210, 120)  # green
                label = f"ID {display_id} | COMPLIANT"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(annotated, (x1, max(0, y1 - 34)), (min(x2, x1 + 760), y1), color, -1)
            cv2.putText(annotated, label[:75], (x1 + 8, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            if confirmed:
                violation_text = ", ".join(raw_items)
                sig = f"{self.session_token}:{worker_key}:{violation_text}"
                evidence_url = ""
                if sig not in self.logged_signatures:
                    if save_evidence:
                        evidence_url = self._save_evidence(annotated, worker_key, violation_text)
                    self._log_violation(camera, worker_key, violation_text, evidence_url)
                    self.logged_signatures.add(sig)
                frame_violations.append({
                    "worker_id": str(display_id),
                    "violation_type": violation_text,
                    "missing_ppe": missing,
                    "phone": phone_inside,
                    "confirmed": True,
                })

        self.last_stats = stats
        return {
            "annotated_frame": annotated,
            "image": bgr_to_data_uri(annotated),
            "stats": stats,
            "violations": frame_violations,
            "logs": self.logs[:50],
        }

    def export_csv(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["time", "camera", "worker_id", "violation_type", "evidence"])
            writer.writeheader()
            for row in reversed(self.logs):
                writer.writerow(row)
        return output_path
