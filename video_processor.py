import cv2
import mediapipe as mp
import math
import os

from centroid_tracker import CentroidTracker
from queue_detector import QueueDetector
from queue_analytics import QueueAnalytics


# File paths
VIDEO_PATH = "food_1.mp4"
MODEL_PATH = "models/efficientdet_lite0.tflite"
OUTPUT_PATH = "outputs/processed_video.mp4"

# Polygon queue region coordinates (from get_coordinates.py)
QUEUE_POLYGON = [
    (415, 514),
    (1865, 768),
    (1898, 890),
    (451, 1096),
]

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Initialize project components
tracker = CentroidTracker(max_distance=50)
queue_detector = QueueDetector(QUEUE_POLYGON)
analytics = QueueAnalytics()

# Initialize MediaPipe
options = mp.tasks.vision.ObjectDetectorOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    score_threshold=0.30,
    category_allowlist=["person"],
    max_results=30
)

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
fps = fps if fps > 0 else 25

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video")

frame_index = 0

try:
    with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # MediaPipe VIDEO mode requires increasing timestamps
            timestamp_ms = int(frame_index * 1000 / fps)

            # Detect people
            results = detector.detect_for_video(
                mp_image, timestamp_ms
            )

            boxes = []

            for detection in results.detections:
                box = detection.bounding_box

                boxes.append((
                    box.origin_x,
                    box.origin_y,
                    box.width,
                    box.height
                ))

            # Track detected people
            tracked_objects = tracker.update(boxes)

            # Identify people inside queue polygon
            queue_people = queue_detector.get_people_in_queue(
                tracked_objects
            )

            # Update analytics using video time
            video_timestamp = frame_index / fps

            analytics.update(
                queue_people,
                timestamp=video_timestamp
            )

            # Draw queue polygon region
            frame = queue_detector.draw_queue_region(frame)

            # Draw detection boxes, centroids, and tracking IDs
            for box in boxes:

                x, y, w, h = box
                cx = int(x + w / 2)
                cy = int(y + h / 2)

                # Find nearest tracked centroid
                if tracked_objects:
                    object_id, centroid = min(
                        tracked_objects.items(),
                        key=lambda item: math.dist(
                            (cx, cy), item[1]
                        )
                    )

                    # Green if inside queue, yellow if outside
                    is_in_queue = object_id in queue_people
                    color = (0, 255, 0) if is_in_queue else (0, 255, 255)

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2
                    )

                    # Draw centroid dot to verify position inside polygon
                    cv2.circle(frame, (cx, cy), 6, color, -1)

                    cv2.putText(
                        frame,
                        f"ID: {object_id}",
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2
                    )

            # Display queue count
            cv2.putText(
                frame,
                f"Queue Count: {len(queue_people)}",
                (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 0, 255),
                4
            )

            # Save processed frame
            writer.write(frame)

            frame_index += 1

            # Debug print every 60 frames
            if frame_index % 60 == 0:
                print(
                    f"[Frame {frame_index}] "
                    f"Detected: {len(boxes)} | "
                    f"Tracked: {len(tracked_objects)} | "
                    f"In Queue: {len(queue_people)} -> {queue_people}"
                )

finally:
    cap.release()
    writer.release()

# Print final analytics
summary = analytics.get_summary()

print("\nVIDEO PROCESSING COMPLETE")
print("Frames processed:", frame_index)
print("Current queue:", summary["current_queue"])
print("Peak queue:", summary["peak_queue"])
print("Average queue:", summary["average_queue"])

print("\nDwell times:")
for person_id, dwell_time in summary["person_dwell_times"].items():
    print(f"Person {person_id}: {dwell_time:.2f} seconds")

print("\nOutput saved:", OUTPUT_PATH)
