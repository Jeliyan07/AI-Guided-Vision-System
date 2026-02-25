import cv2
import pyttsx3
from ultralytics import YOLO
import time
import threading
from collections import defaultdict
from typing import List, Dict, Tuple, Set
import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

class Config:
    # Camera settings
    PHONE_IP = "10.94.183.175:8080"  # <--- Updated IP
    FRAME_WIDTH = 416
    FRAME_HEIGHT = 416
    FPS = 30
    CAMERA_BUFFER_SIZE = 1

    # Detection settings
    MODEL_PATH = 'yolov8n.pt'
    CONFIDENCE_THRESHOLD = 0.5
    FRAME_SKIP = 3
    IMG_SIZE = 416
    USE_MPS = True

    # Person detection filtering
    MIN_PERSON_AREA = 15000
    PERSON_ASPECT_RATIO_MIN = 0.3
    PERSON_ASPECT_RATIO_MAX = 1.2

    # TTS settings
    SPEECH_RATE = 180
    SPEECH_VOLUME = 1.0

    # Intelligent announcement settings
    SCENE_DESCRIPTION_INTERVAL = 5.0
    CHANGE_ANNOUNCEMENT_INTERVAL = 1.5

    # Spatial awareness
    CLOSE_THRESHOLD = 0.4
    FAR_THRESHOLD = 0.15


class TTSEngine:
    """Non-blocking Text-to-Speech with priority queue."""

    def __init__(self, rate: int = Config.SPEECH_RATE, volume: float = Config.SPEECH_VOLUME):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', rate)
        self.engine.setProperty('volume', volume)

        self.queue = []
        self.priority_queue = []
        self.lock = threading.Lock()
        self.running = True
        self.event = threading.Event()
        self.currently_speaking = False

        self.thread = threading.Thread(target=self._process_queue, daemon=True)
        self.thread.start()
        logger.info("TTS Engine ready")

    def _process_queue(self):
        while self.running:
            self.event.wait(timeout=0.1)

            with self.lock:
                if self.priority_queue:
                    text = self.priority_queue.pop(0)
                elif self.queue:
                    text = self.queue.pop(0)
                else:
                    self.event.clear()
                    self.currently_speaking = False
                    continue

                self.currently_speaking = True

            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                logger.error(f"TTS error: {e}")

            time.sleep(0.1)

    def speak(self, text: str, priority: bool = False):
        with self.lock:
            if priority:
                self.priority_queue.append(text)
            else:
                if len(self.queue) < 2:
                    self.queue.append(text)
            self.event.set()

    def is_speaking(self) -> bool:
        return self.currently_speaking

    def clear_queue(self):
        with self.lock:
            self.queue.clear()

    def stop(self):
        self.running = False
        self.event.set()
        self.thread.join(timeout=2)


class SceneAnalyzer:
    """Analyzes scene and creates contextual descriptions for blind users."""

    def __init__(self):
        self.previous_objects: Set[str] = set()
        self.object_positions: Dict[str, str] = {}
        self.important_objects = {
            'person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle',
            'dog', 'cat', 'chair', 'door', 'stairs', 'traffic light',
            'stop sign', 'bench', 'handbag', 'bottle', 'cup', 'bowl'
        }

    def get_position_description(self, center_x: int, frame_width: int) -> str:
        ratio = center_x / frame_width
        if ratio < 0.33:
            return "on your left"
        elif ratio > 0.67:
            return "on your right"
        else:
            return "in front of you"

    def get_distance_description(self, box: Tuple[int, int, int, int], frame_height: int) -> str:
        _, y1, _, y2 = box
        object_height = y2 - y1
        height_ratio = object_height / frame_height

        if height_ratio > Config.CLOSE_THRESHOLD:
            return "very close"
        elif height_ratio < Config.FAR_THRESHOLD:
            return "far away"
        else:
            return "nearby"

    def describe_scene(self, detections: List[Dict], frame_width: int, frame_height: int) -> str:
        if not detections:
            return "The area appears clear"

        current_objects = set()
        object_groups = defaultdict(list)

        for det in detections:
            label = det['label']
            current_objects.add(label)

            position = self.get_position_description(det['center_x'], frame_width)
            distance = self.get_distance_description(det['box'], frame_height)

            object_groups[label].append({
                'position': position,
                'distance': distance,
                'box': det['box']
            })

        priority_items = []
        other_items = []

        for label, items in object_groups.items():
            count = len(items)
            main_item = max(items, key=lambda x: (x['box'][3] - x['box'][1]))

            if count == 1:
                desc = f"a {label} {main_item['distance']} {main_item['position']}"
            else:
                desc = f"{count} {self._pluralize(label)} {main_item['position']}"

            if label in self.important_objects:
                priority_items.append(desc)
            else:
                other_items.append(desc)

        all_items = priority_items + other_items[:2]

        if len(all_items) == 1:
            return f"I see {all_items[0]}"
        elif len(all_items) == 2:
            return f"I see {all_items[0]} and {all_items[1]}"
        else:
            return f"I see {', '.join(all_items[:-1])}, and {all_items[-1]}"

    def detect_changes(self, current_objects: Set[str]) -> Tuple[Set[str], Set[str]]:
        new_objects = current_objects - self.previous_objects
        removed_objects = self.previous_objects - current_objects
        self.previous_objects = current_objects.copy()
        return new_objects, removed_objects

    def announce_changes(self, new_objects: Set[str], removed_objects: Set[str]) -> str:
        announcements = []

        important_new = new_objects & self.important_objects
        important_removed = removed_objects & self.important_objects

        if important_new:
            if len(important_new) == 1:
                announcements.append(f"New: {list(important_new)[0]} detected")
            else:
                announcements.append("New objects detected")

        if important_removed:
            if len(important_removed) == 1:
                announcements.append(f"{list(important_removed)[0]} is gone")

        return ". ".join(announcements)

    def _pluralize(self, word: str) -> str:
        if word == 'person':
            return 'people'
        elif word.endswith(('s', 'x', 'z', 'ch', 'sh')):
            return word + 'es'
        elif word.endswith('y') and word[-2] not in 'aeiou':
            return word[:-1] + 'ies'
        else:
            return word + 's'


class ObjectDetector:
    """YOLO object detection optimized for M2."""

    def __init__(self):
        self.model = YOLO(Config.MODEL_PATH)
        self.device = self._get_device()

        if self.device == 'mps':
            try:
                self.model.to('mps')
                logger.info("Using Apple Silicon GPU (MPS)")
            except:
                self.device = 'cpu'
                logger.info("Using CPU")

        self.last_detections = []

    def _get_device(self) -> str:
        try:
            import torch
            if torch.backends.mps.is_available() and Config.USE_MPS:
                return 'mps'
            elif torch.cuda.is_available():
                return '0'
        except:
            pass
        return 'cpu'

    def detect(self, frame) -> List[Dict]:
        results = self.model(
            frame,
            conf=Config.CONFIDENCE_THRESHOLD,
            verbose=False,
            imgsz=Config.IMG_SIZE,
            device=self.device
        )

        detections = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.model.names[cls]

                x1, y1, x2, y2 = [int(x) for x in box.xyxy[0]]

                if label == 'person':
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    aspect_ratio = width / height if height > 0 else 0

                    if area < Config.MIN_PERSON_AREA:
                        continue
                    if aspect_ratio < Config.PERSON_ASPECT_RATIO_MIN or aspect_ratio > Config.PERSON_ASPECT_RATIO_MAX:
                        continue

                detections.append({
                    'label': label,
                    'confidence': conf,
                    'box': (x1, y1, x2, y2),
                    'center_x': (x1 + x2) // 2
                })

        self.last_detections = detections
        return detections


class VisionAssistant:
    """Intelligent vision assistant for blind users."""

    def __init__(self):
        self.tts = TTSEngine()
        self.detector = ObjectDetector()
        self.analyzer = SceneAnalyzer()
        self.cap = None
        self.running = False

    def initialize(self) -> bool:
        try:
            # If your camera supports HTTPS, replace http -> https
            stream_url = f"http://{Config.PHONE_IP}/videofeed"  # <--- Updated URL

            self.cap = cv2.VideoCapture(stream_url)

            if not self.cap.isOpened():
                logger.error(f"Cannot connect to camera at {stream_url}")
                logger.info("Check: 1) IP Webcam running 2) Same network 3) Correct IP")
                return False

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, Config.CAMERA_BUFFER_SIZE)

            dummy = np.zeros((Config.FRAME_HEIGHT, Config.FRAME_WIDTH, 3), dtype=np.uint8)
            self.detector.detect(dummy)

            logger.info("Vision Assistant ready")
            self.tts.speak("Vision assistant started. I will describe your surroundings.", priority=True)
            return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    def draw_detections(self, frame, detections: List[Dict]):
        for det in detections:
            x1, y1, x2, y2 = det['box']
            label = det['label']

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    def run(self):
        if not self.initialize():
            return

        self.running = True
        frame_count = 0
        last_scene_description = time.time()
        last_change_check = time.time()

        logger.info("Press 'q' to quit, 'd' for immediate description")

        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue

                frame_count += 1
                frame_height, frame_width = frame.shape[:2]

                if frame_count % Config.FRAME_SKIP == 0:
                    detections = self.detector.detect(frame)

                    current_time = time.time()
                    current_objects = {det['label'] for det in detections}

                    if current_time - last_change_check > Config.CHANGE_ANNOUNCEMENT_INTERVAL:
                        new_objs, removed_objs = self.analyzer.detect_changes(current_objects)
                        change_msg = self.analyzer.announce_changes(new_objs, removed_objs)

                        if change_msg and not self.tts.is_speaking():
                            self.tts.speak(change_msg, priority=True)

                        last_change_check = current_time

                    if current_time - last_scene_description > Config.SCENE_DESCRIPTION_INTERVAL:
                        scene_desc = self.analyzer.describe_scene(detections, frame_width, frame_height)
                        self.tts.speak(scene_desc)
                        last_scene_description = current_time
                else:
                    detections = self.detector.last_detections

                if detections:
                    self.draw_detections(frame, detections)

                cv2.imshow('Vision Assistant', frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Exiting...")
                    break
                elif key == ord('d'):
                    detections = self.detector.detect(frame)
                    scene_desc = self.analyzer.describe_scene(detections, frame_width, frame_height)
                    self.tts.speak(scene_desc, priority=True)
                    logger.info(f"On-demand: {scene_desc}")

        except KeyboardInterrupt:
            logger.info("Interrupted")
        except Exception as e:
            logger.error(f"Error: {e}")
        finally:
            self.cleanup()

    def cleanup(self):
        logger.info("Shutting down...")

        if self.cap:
            self.cap.release()

        cv2.destroyAllWindows()

        self.tts.speak("Vision assistant stopped", priority=True)
        time.sleep(1.5)
        self.tts.stop()

        logger.info("Goodbye")


if __name__ == "__main__":
    assistant = VisionAssistant()
    assistant.run()
