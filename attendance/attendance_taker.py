"""
Real-time face recognition attendance application.

Performance design:
- The camera is read in a dedicated thread that keeps only the
  newest frame.
- The display loop reads the latest frame, draws cached results,
  and displays the frame without waiting for recognition.
- Face detection and recognition run in a worker thread.
- Recently recognized faces are tracked between recognition
  cycles to reduce repeated descriptor calculations.
- Attendance recording and voice messages run in a background
  executor.

Recognition display:
- A registered student is displayed as:

      Student Name — 90.78%

- The percentage is a normalized match score calculated from
  the facial-descriptor distance.
- The match score is not a calibrated probability and is not
  the overall recognition accuracy of the system.

Voice:
- A short fixed message is spoken without the student's name.
"""

import csv
import logging
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import dlib
import numpy as np

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
)

from attendance.voice_service import VoiceService

from database.db_utils import (
    get_students,
    init_db,
    record_attendance,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "trained_model"
)

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "models"
    / "embeddings"
    / "features_all.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

# Smaller values produce stricter face matching.
THRESHOLD = 0.4

# Decimal places shown in the match score.
MATCH_SCORE_DECIMALS = 2

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

WINDOW_NAME = "Face Attendance"

# Voice messages do not include the student's name.
CHECK_IN_MESSAGE = "Welcome"
CHECK_OUT_MESSAGE = "Goodbye"


# ============================================================
# PERFORMANCE SETTINGS
# ============================================================

# Detect faces in a smaller copy of the camera frame.
# Lower values are faster but may miss small or distant faces.
DETECT_SCALE = 0.5

# Recognize at most this number of faces in each processing cycle.
MAX_FACES = 3

# Pause between recognition cycles.
PROCESS_INTERVAL = 0.08

# Reuse an existing recognized identity for this duration before
# calculating another facial descriptor.
REVERIFY_SECONDS = 2.0

# Keep drawing the latest face boxes for this duration if the
# detector temporarily misses a face.
HOLD_SECONDS = 0.4

# Minimum Intersection over Union required to treat a newly
# detected face as the same tracked face.
TRACK_IOU = 0.3

# A recognized student must remain absent for this duration before
# the application attempts attendance again.
ABSENCE_SECONDS = 5.0


# ============================================================
# REQUIRED DLIB MODEL FILES
# ============================================================

SHAPE_PREDICTOR_FILE = (
    MODEL_DIR
    / "shape_predictor_68_face_landmarks.dat"
)

FACE_RECOGNITION_MODEL_FILE = (
    MODEL_DIR
    / "dlib_face_recognition_resnet_model_v1.dat"
)


def validate_model_files():
    """
    Confirm that the required Dlib model files exist.
    """

    if not SHAPE_PREDICTOR_FILE.exists():
        raise FileNotFoundError(
            "Shape predictor model was not found:\n"
            f"{SHAPE_PREDICTOR_FILE}"
        )

    if not FACE_RECOGNITION_MODEL_FILE.exists():
        raise FileNotFoundError(
            "Face recognition model was not found:\n"
            f"{FACE_RECOGNITION_MODEL_FILE}"
        )


validate_model_files()


# ============================================================
# DLIB INITIALIZATION
# ============================================================

detector = dlib.get_frontal_face_detector()

predictor = dlib.shape_predictor(
    str(SHAPE_PREDICTOR_FILE)
)

face_recognition_model = (
    dlib.face_recognition_model_v1(
        str(FACE_RECOGNITION_MODEL_FILE)
    )
)

# Create missing database tables if required.
init_db()


# ============================================================
# GENERAL HELPERS
# ============================================================

def iou(box_a, box_b):
    """
    Calculate Intersection over Union for two face boxes.

    Each box uses this format:

        (
            left,
            top,
            right,
            bottom,
        )
    """

    x1 = max(
        box_a[0],
        box_b[0],
    )

    y1 = max(
        box_a[1],
        box_b[1],
    )

    x2 = min(
        box_a[2],
        box_b[2],
    )

    y2 = min(
        box_a[3],
        box_b[3],
    )

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    if intersection == 0:
        return 0.0

    area_a = (
        (box_a[2] - box_a[0])
        * (box_a[3] - box_a[1])
    )

    area_b = (
        (box_b[2] - box_b[0])
        * (box_b[3] - box_b[1])
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / float(union)


def distance_to_match_score(
    distance,
    threshold,
    strong_distance=0.20,
):
    """
    Convert an accepted face-descriptor distance into a
    user-facing percentage.

    Display mapping:
    - distance <= 0.20 maps to 95%
    - distance between 0.20 and the threshold maps to 95%-50%
    - distance >= threshold is rejected and maps to 0%

    This percentage is a normalized match score.
    It is not a calibrated probability or overall accuracy.
    """

    if distance is None:
        return 0.0

    if threshold <= strong_distance:
        return 0.0

    if distance >= threshold:
        return 0.0

    if distance <= strong_distance:
        return 95.0

    score = 95.0 - (
        (
            distance - strong_distance
        )
        / (
            threshold - strong_distance
        )
    ) * 45.0

    return max(
        50.0,
        min(95.0, score),
    )

def load_label_font(font_size=20):
    """
    Load a Unicode TrueType font.

    Pillow is used because OpenCV's Hershey fonts do not reliably
    support the Unicode em dash in a label such as:

        An Srey Pov — 90.78%
    """

    font_candidates = []

    if platform.system() == "Windows":
        font_candidates.extend(
            [
                Path(
                    "C:/Windows/Fonts/segoeui.ttf"
                ),
                Path(
                    "C:/Windows/Fonts/arial.ttf"
                ),
            ]
        )

    else:
        font_candidates.extend(
            [
                Path(
                    "/usr/share/fonts/truetype/"
                    "dejavu/DejaVuSans.ttf"
                ),
                Path(
                    "/usr/share/fonts/truetype/"
                    "liberation2/"
                    "LiberationSans-Regular.ttf"
                ),
                Path(
                    "/usr/share/fonts/truetype/"
                    "freefont/FreeSans.ttf"
                ),
            ]
        )

    for font_path in font_candidates:
        if not font_path.exists():
            continue

        try:
            return ImageFont.truetype(
                str(font_path),
                font_size,
            )

        except OSError:
            continue

    logging.warning(
        "A Unicode TrueType font was not found. "
        "The default Pillow font will be used."
    )

    return ImageFont.load_default()


# ============================================================
# THREADED CAMERA READER
# ============================================================

class CameraStream:
    """
    Read frames continuously in a background thread.

    Only the newest frame is retained. This avoids a growing queue
    of old frames when recognition processing takes longer than
    camera acquisition.
    """

    def __init__(self, capture):
        self.capture = capture

        self.frame = None
        self.running = True
        self.failed = False

        self.lock = threading.Lock()
        self.new_frame = threading.Event()

        self.thread = threading.Thread(
            target=self._update,
            daemon=True,
        )

        self.thread.start()

    def _update(self):
        while self.running:
            success, frame = self.capture.read()

            if not success or frame is None:
                self.failed = True
                self.new_frame.set()
                break

            with self.lock:
                self.frame = frame

            self.new_frame.set()

    def read(self, timeout=1.0):
        """
        Return the newest unseen frame.

        Returns None when reading times out or the camera fails.
        """

        if not self.new_frame.wait(timeout):
            return None

        self.new_frame.clear()

        if self.failed:
            return None

        with self.lock:
            if self.frame is None:
                return None

            return self.frame.copy()

    def stop(self):
        self.running = False

        self.thread.join(
            timeout=2.0
        )


# ============================================================
# FACE RECOGNIZER
# ============================================================

class FaceRecognizer:
    def __init__(self):
        self.font = (
            cv2.FONT_HERSHEY_SIMPLEX
        )

        self.label_font = load_label_font(
            font_size=20
        )

        self.voice = VoiceService(
            rate=165,
            volume=1.0,
        )

        # Attendance work is separated from recognition so camera
        # processing does not wait for the database or voice output.
        self.attendance_executor = (
            ThreadPoolExecutor(
                max_workers=1
            )
        )

        # ----------------------------------------------------
        # FPS information
        # ----------------------------------------------------

        self.frame_start_time = time.time()

        self.fps = 0.0
        self.fps_show = 0.0

        self.last_fps_update = (
            time.time()
        )

        self.frame_count = 0

        # ----------------------------------------------------
        # Registered face information
        # ----------------------------------------------------

        self.known_ids = []

        self.known_features = np.empty(
            (0, 128),
            dtype=np.float64,
        )

        self.student_names = {}

        # ----------------------------------------------------
        # Shared recognition results
        # ----------------------------------------------------

        self.result_lock = (
            threading.Lock()
        )

        self.cached_faces = []

        # Each result contains:
        # - student_id
        # - name
        # - distance
        # - match_score
        self.cached_results = []

        self.current_frame_face_count = 0
        self.last_face_time = 0.0

        # ----------------------------------------------------
        # Recognition-worker state
        # ----------------------------------------------------

        self.tracks = []

        # student_id -> last visible time
        self.last_seen = {}

        # ----------------------------------------------------
        # Frame handoff
        # ----------------------------------------------------

        self.frame_lock = (
            threading.Lock()
        )

        self.pending_frame = None
        self.frame_event = threading.Event()

        self.worker_running = False
        self.worker_thread = None

    # ========================================================
    # LOAD FACE DATABASE
    # ========================================================

    def get_face_database(self):
        """
        Load student names and registered facial descriptors.

        Expected CSV format:

            student_id,
            feature_1,
            feature_2,
            ...
            feature_128
        """

        students = get_students()

        self.student_names = {
            student["id"]:
                student["full_name"]
            for student in students
        }

        if not self.student_names:
            logging.error(
                "No students were found in the database."
            )

            return False

        if not EMBEDDINGS_FILE.exists():
            logging.error(
                "Face embeddings file was not found: %s",
                EMBEDDINGS_FILE,
            )

            logging.info(
                "Register student faces, then run: "
                "python -m face_recognition.train_model"
            )

            return False

        known_ids = []
        known_features = []

        try:
            with EMBEDDINGS_FILE.open(
                mode="r",
                newline="",
                encoding="utf-8",
            ) as csv_file:
                reader = csv.reader(
                    csv_file
                )

                for row_number, row in enumerate(
                    reader,
                    start=1,
                ):
                    if len(row) != 129:
                        logging.warning(
                            "Skipping embeddings row %s: "
                            "expected 129 columns but found %s.",
                            row_number,
                            len(row),
                        )

                        continue

                    try:
                        student_id = int(
                            row[0]
                        )

                        feature_vector = [
                            float(value)
                            for value in row[1:]
                        ]

                    except ValueError:
                        logging.warning(
                            "Skipping invalid embeddings "
                            "row %s.",
                            row_number,
                        )

                        continue

                    if (
                        student_id
                        not in self.student_names
                    ):
                        logging.warning(
                            "Skipping student ID %s because "
                            "the student does not exist in "
                            "the database.",
                            student_id,
                        )

                        continue

                    known_ids.append(
                        student_id
                    )

                    known_features.append(
                        feature_vector
                    )

        except OSError as error:
            logging.error(
                "Could not read the embeddings file: %s",
                error,
            )

            return False

        if not known_ids:
            logging.error(
                "No valid face embeddings were found."
            )

            return False

        self.known_ids = known_ids

        self.known_features = np.asarray(
            known_features,
            dtype=np.float64,
        )

        logging.info(
            "Loaded %s registered face embedding(s).",
            len(self.known_ids),
        )

        logging.info(
            "Loaded %s student record(s).",
            len(self.student_names),
        )

        return True

    # ========================================================
    # FPS CALCULATION
    # ========================================================

    def update_fps(self):
        current_time = time.time()

        frame_time = (
            current_time
            - self.frame_start_time
        )

        if frame_time > 0:
            current_fps = (
                1.0
                / frame_time
            )

            self.fps = (
                0.9 * self.fps
                + 0.1 * current_fps
            )

        if (
            current_time
            - self.last_fps_update
            >= 1.0
        ):
            self.fps_show = self.fps

            self.last_fps_update = (
                current_time
            )

        self.frame_start_time = (
            current_time
        )

    # ========================================================
    # CAMERA INFORMATION
    # ========================================================

    def draw_note(self, frame):
        cv2.putText(
            frame,
            "Face Attendance Management System",
            (20, 40),
            self.font,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        information = (
            (
                90,
                f"Frame: {self.frame_count}",
            ),
            (
                120,
                f"FPS: {self.fps_show:.1f}",
            ),
            (
                150,
                (
                    "Faces: "
                    f"{self.current_frame_face_count}"
                ),
            ),
        )

        for y_position, text in information:
            cv2.putText(
                frame,
                text,
                (20, y_position),
                self.font,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    # ========================================================
    # VOICE
    # ========================================================

    def announce(
        self,
        record_type,
        status,
    ):
        """
        Speak a short message without the student's name.
        """

        if record_type == "check-in":
            text = CHECK_IN_MESSAGE
        else:
            text = CHECK_OUT_MESSAGE

        speak = getattr(
            self.voice,
            "speak",
            None,
        )

        if callable(speak):
            return speak(text) is not False

        if record_type == "check-in":
            return self.voice.welcome(
                "",
                status=status,
            )

        return self.voice.goodbye(
            "",
            status=status,
        )

    # ========================================================
    # ATTENDANCE BACKGROUND TASK
    # ========================================================

    def attendance(
        self,
        student_id,
    ):
        """
        Record attendance and queue a voice message.
        """

        name = self.student_names.get(
            student_id,
            f"Student {student_id}",
        )

        try:
            result = record_attendance(
                student_id
            )

        except Exception:
            logging.exception(
                "Could not record attendance for %s.",
                name,
            )

            return

        if result is None:
            logging.info(
                "%s already has the applicable "
                "attendance record for today.",
                name,
            )

            return

        (
            record_type,
            status,
            attendance_time,
        ) = result

        logging.info(
            "%s: %s at %s, status: %s",
            name,
            record_type,
            attendance_time,
            status,
        )

        if record_type not in (
            "check-in",
            "check-out",
        ):
            return

        try:
            queued = self.announce(
                record_type,
                status,
            )

        except Exception:
            logging.exception(
                "Voice message failed for %s.",
                name,
            )

            return

        if queued:
            logging.info(
                "Voice message queued for %s.",
                name,
            )

        else:
            logging.warning(
                "Voice message could not be "
                "queued for %s.",
                name,
            )

    # ========================================================
    # RECOGNIZE ONE FACE
    # ========================================================

    def recognize_face(
        self,
        rgb_frame,
        face,
    ):
        """
        Recognize one detected face.

        Returns a four-value tuple:

            (
                student_id,
                display_name,
                descriptor_distance,
                match_score,
            )

        A recognized student returns a database ID and a normalized
        score.

        An unknown face returns:

            (
                None,
                "Unknown",
                nearest_distance,
                0.0,
            )
        """

        shape = predictor(
            rgb_frame,
            face,
        )

        descriptor = np.asarray(
            face_recognition_model.compute_face_descriptor(
                rgb_frame,
                shape,
            ),
            dtype=np.float64,
        )

        if len(self.known_features) == 0:
            return (
                None,
                "Unknown",
                None,
                0.0,
            )

        distances = np.linalg.norm(
            self.known_features
            - descriptor,
            axis=1,
        )

        nearest_index = int(
            np.argmin(distances)
        )

        nearest_distance = float(
            distances[nearest_index]
        )

        if nearest_distance < THRESHOLD:
            student_id = self.known_ids[
                nearest_index
            ]

            name = self.student_names.get(
                student_id,
                f"Student {student_id}",
            )

            match_score = (
                distance_to_match_score(
                    nearest_distance,
                    THRESHOLD,
                )
            )

            return (
                student_id,
                name,
                nearest_distance,
                match_score,
            )

        return (
            None,
            "Unknown",
            nearest_distance,
            0.0,
        )

    # ========================================================
    # DETECT AND RECOGNIZE
    # ========================================================

    def process_frame(self, frame):
        """
        Detect, track, and recognize faces in one worker frame.
        """

        now = time.time()

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        if DETECT_SCALE != 1.0:
            small_frame = cv2.resize(
                rgb_frame,
                (0, 0),
                fx=DETECT_SCALE,
                fy=DETECT_SCALE,
                interpolation=cv2.INTER_AREA,
            )

        else:
            small_frame = rgb_frame

        small_faces = detector(
            small_frame,
            0,
        )

        inverse_scale = (
            1.0
            / DETECT_SCALE
        )

        faces = [
            dlib.rectangle(
                int(
                    face.left()
                    * inverse_scale
                ),
                int(
                    face.top()
                    * inverse_scale
                ),
                int(
                    face.right()
                    * inverse_scale
                ),
                int(
                    face.bottom()
                    * inverse_scale
                ),
            )
            for face in small_faces
        ]

        # Process larger faces first.
        faces.sort(
            key=lambda face: (
                face.width()
                * face.height()
            ),
            reverse=True,
        )

        faces = faces[
            :MAX_FACES
        ]

        old_tracks = self.tracks
        used_track_indexes = set()

        new_tracks = []

        for face in faces:
            # Safe default values for every detected face.
            student_id = None
            name = "Unknown"
            distance = None
            match_score = 0.0
            verified_at = now

            box = (
                face.left(),
                face.top(),
                face.right(),
                face.bottom(),
            )

            # Find the best matching tracked face.
            best_index = None
            best_iou = TRACK_IOU

            for index, track in enumerate(
                old_tracks
            ):
                if index in used_track_indexes:
                    continue

                overlap = iou(
                    box,
                    track["box"],
                )

                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index

            reused = False

            if best_index is not None:
                used_track_indexes.add(
                    best_index
                )

                track = old_tracks[
                    best_index
                ]

                if (
                    track["student_id"]
                    is not None
                    and (
                        now
                        - track["verified_at"]
                    )
                    < REVERIFY_SECONDS
                ):
                    student_id = track[
                        "student_id"
                    ]

                    name = track[
                        "name"
                    ]

                    distance = track.get(
                        "distance"
                    )

                    match_score = float(
                        track.get(
                            "match_score",
                            0.0,
                        )
                    )

                    verified_at = track[
                        "verified_at"
                    ]

                    reused = True

            if not reused:
                (
                    student_id,
                    name,
                    distance,
                    match_score,
                ) = self.recognize_face(
                    rgb_frame,
                    face,
                )

                verified_at = now

                if student_id is not None:
                    logging.info(
                        "Face match: name=%s, "
                        "distance=%.4f, "
                        "match_score=%.2f%%",
                        name,
                        distance,
                        match_score,
                    )

                elif distance is not None:
                    logging.debug(
                        "Unknown face: "
                        "nearest_distance=%.4f",
                        distance,
                    )

            new_tracks.append(
                {
                    "box": box,
                    "student_id": student_id,
                    "name": name,
                    "distance": distance,
                    "match_score": match_score,
                    "verified_at": verified_at,
                }
            )

            if student_id is None:
                continue

            last_seen_time = (
                self.last_seen.get(
                    student_id
                )
            )

            if (
                last_seen_time is None
                or (
                    now
                    - last_seen_time
                )
                > ABSENCE_SECONDS
            ):
                logging.info(
                    "Recognized student: %s",
                    name,
                )

                self.attendance_executor.submit(
                    self.attendance,
                    student_id,
                )

            self.last_seen[
                student_id
            ] = now

        self.tracks = new_tracks

        boxes = [
            track["box"]
            for track in new_tracks
        ]

        results = [
            {
                "student_id":
                    track["student_id"],

                "name":
                    track["name"],

                "distance":
                    track.get(
                        "distance"
                    ),

                "match_score":
                    track.get(
                        "match_score",
                        0.0,
                    ),
            }
            for track in new_tracks
        ]

        with self.result_lock:
            if boxes:
                self.cached_faces = boxes
                self.cached_results = results

                self.current_frame_face_count = (
                    len(boxes)
                )

                self.last_face_time = now

            elif (
                now
                - self.last_face_time
                > HOLD_SECONDS
            ):
                self.cached_faces = []
                self.cached_results = []

                self.current_frame_face_count = 0

    # ========================================================
    # RECOGNITION WORKER THREAD
    # ========================================================

    def worker_loop(self):
        while self.worker_running:
            if not self.frame_event.wait(
                0.5
            ):
                continue

            self.frame_event.clear()

            with self.frame_lock:
                frame = self.pending_frame
                self.pending_frame = None

            if frame is None:
                continue

            try:
                self.process_frame(
                    frame
                )

            except Exception:
                logging.exception(
                    "Recognition cycle failed."
                )

            # Leave CPU resources for the display loop.
            time.sleep(
                PROCESS_INTERVAL
            )

    def submit_frame(self, frame):
        """
        Give the recognition worker the newest frame.

        If a frame is already waiting, the display loop continues
        without adding another frame.
        """

        if self.pending_frame is not None:
            return

        with self.frame_lock:
            self.pending_frame = (
                frame.copy()
            )

        self.frame_event.set()

    # ========================================================
    # DRAW FACE RESULTS
    # ========================================================

    def draw_face_results(self, frame):
        """
        Draw face boxes, names, and normalized match scores.

        Pillow renders all labels in one conversion so the Unicode
        em dash can be displayed without converting the full frame
        separately for every face.
        """

        frame_height, frame_width = (
            frame.shape[:2]
        )

        with self.result_lock:
            faces = list(
                self.cached_faces
            )

            results = list(
                self.cached_results
            )

        if not faces:
            return

        labels_to_draw = []

        for (
            left,
            top,
            right,
            bottom,
        ), result in zip(
            faces,
            results,
        ):
            left = max(
                0,
                left,
            )

            top = max(
                0,
                top,
            )

            right = min(
                frame_width - 1,
                right,
            )

            bottom = min(
                frame_height - 1,
                bottom,
            )

            recognized = (
                result["student_id"]
                is not None
            )

            if recognized:
                color = (
                    0,
                    255,
                    0,
                )

                match_score = float(
                    result.get(
                        "match_score",
                        0.0,
                    )
                )

                display_label = (
                    f"{result['name']} — "
                    f"{match_score:.{MATCH_SCORE_DECIMALS}f}%"
                )

            else:
                color = (
                    0,
                    0,
                    255,
                )

                display_label = (
                    "Unknown"
                )

            cv2.rectangle(
                frame,
                (
                    left,
                    top,
                ),
                (
                    right,
                    bottom,
                ),
                color,
                2,
            )

            label_y = max(
                5,
                top - 27,
            )

            labels_to_draw.append(
                {
                    "text":
                        display_label,

                    "position":
                        (
                            left,
                            label_y,
                        ),

                    "color":
                        color,
                }
            )

        # Convert once, draw every Unicode label, then convert back.
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        pil_image = Image.fromarray(
            rgb_frame
        )

        draw = ImageDraw.Draw(
            pil_image
        )

        for label in labels_to_draw:
            bgr_color = label[
                "color"
            ]

            rgb_color = (
                bgr_color[2],
                bgr_color[1],
                bgr_color[0],
            )

            draw.text(
                label["position"],
                label["text"],
                font=self.label_font,
                fill=rgb_color,
                stroke_width=1,
                stroke_fill=(
                    0,
                    0,
                    0,
                ),
            )

        updated_frame = cv2.cvtColor(
            np.asarray(pil_image),
            cv2.COLOR_RGB2BGR,
        )

        frame[:, :] = updated_frame

    # ========================================================
    # CREATE CAMERA
    # ========================================================

    def create_camera(self):
        """
        Use DirectShow on Windows and the default camera backend
        on Linux or Raspberry Pi OS.
        """

        if platform.system() == "Windows":
            capture = cv2.VideoCapture(
                CAMERA_INDEX,
                cv2.CAP_DSHOW,
            )

            if capture.isOpened():
                return capture

            capture.release()

        return cv2.VideoCapture(
            CAMERA_INDEX
        )

    # ========================================================
    # MAIN CAMERA LOOP
    # ========================================================

    def run(self):
        capture = None
        stream = None

        try:
            if not self.get_face_database():
                logging.error(
                    "Face recognition cannot start "
                    "because the face database is "
                    "unavailable."
                )

                return

            if not self.voice.engine_available:
                logging.warning(
                    "Voice service is unavailable. "
                    "Face recognition and attendance "
                    "will continue without sound."
                )

            capture = self.create_camera()

            if not capture.isOpened():
                raise RuntimeError(
                    "Could not open camera index "
                    f"{CAMERA_INDEX}."
                )

            # MJPG commonly improves USB webcam frame rate.
            capture.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(
                    *"MJPG"
                ),
            )

            capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                CAMERA_WIDTH,
            )

            capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                CAMERA_HEIGHT,
            )

            capture.set(
                cv2.CAP_PROP_FPS,
                CAMERA_FPS,
            )

            # Minimize delayed buffered frames.
            capture.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1,
            )

            stream = CameraStream(
                capture
            )

            self.worker_running = True

            self.worker_thread = threading.Thread(
                target=self.worker_loop,
                daemon=True,
            )

            self.worker_thread.start()

            cv2.namedWindow(
                WINDOW_NAME,
                cv2.WINDOW_NORMAL,
            )

            logging.info(
                "Camera started successfully."
            )

            logging.info(
                "Press Q to quit."
            )

            while True:
                frame = stream.read()

                if frame is None:
                    logging.error(
                        "Could not read a frame "
                        "from the camera."
                    )

                    break

                if (
                    frame.shape[1]
                    != CAMERA_WIDTH
                    or frame.shape[0]
                    != CAMERA_HEIGHT
                ):
                    frame = cv2.resize(
                        frame,
                        (
                            CAMERA_WIDTH,
                            CAMERA_HEIGHT,
                        ),
                    )

                # Mirror the camera preview.
                frame = cv2.flip(
                    frame,
                    1,
                )

                # Send the newest frame to the worker.
                self.submit_frame(
                    frame
                )

                # Draw the latest cached results.
                self.draw_face_results(
                    frame
                )

                self.frame_count += 1

                self.update_fps()

                self.draw_note(
                    frame
                )

                cv2.imshow(
                    WINDOW_NAME,
                    frame,
                )

                key = (
                    cv2.waitKey(1)
                    & 0xFF
                )

                if key == ord("q"):
                    logging.info(
                        "Quit command received."
                    )

                    break

                if (
                    cv2.getWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_VISIBLE,
                    )
                    < 1
                ):
                    logging.info(
                        "Camera window was closed."
                    )

                    break

        except KeyboardInterrupt:
            logging.info(
                "Attendance recognition was stopped."
            )

        except Exception:
            logging.exception(
                "Unexpected error in the face "
                "recognition application."
            )

        finally:
            self.worker_running = False
            self.frame_event.set()

            if self.worker_thread is not None:
                self.worker_thread.join(
                    timeout=3.0
                )

            if stream is not None:
                stream.stop()

            if capture is not None:
                capture.release()

            cv2.destroyAllWindows()

            # Finish pending attendance operations,
            # then finish queued voice output.
            self.attendance_executor.shutdown(
                wait=True
            )

            self.voice.wait_until_finished()
            self.voice.close()

            logging.info(
                "Camera and voice resources released."
            )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        ),
    )

    recognizer = FaceRecognizer()
    recognizer.run()


if __name__ == "__main__":
    main()