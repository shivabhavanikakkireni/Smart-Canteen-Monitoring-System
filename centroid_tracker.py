import math
import cv2
import numpy as np


class CentroidTracker:

    def __init__(
        self,
        max_distance=50,
        max_disappeared=15,
        memory_frames=60,
        reid_distance=120,
        color_threshold=0.55,
    ):
        self.next_object_id = 1
        self.objects = {}          # Active IDs: {id: (cx, cy)}
        self.disappeared = {}      # Missed frame count: {id: count}
        self.histograms = {}       # Color fingerprint: {id: hist}

        # Short-term memory for recently disappeared people:
        # {id: {"centroid": (cx, cy), "hist": hist, "age": frames_since_lost}}
        self.memory = {}

        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.memory_frames = memory_frames
        self.reid_distance = reid_distance
        self.color_threshold = color_threshold

    def _compute_color_hist(self, frame, box):
        """Extracts a normalized HSV color fingerprint from the person's torso."""
        if frame is None:
            return None

        h_img, w_img = frame.shape[:2]
        x, y, w, h = box

        # Focus on the torso area (avoids background around head and feet)
        x1 = max(0, int(x + w * 0.2))
        x2 = min(w_img, int(x + w * 0.8))
        y1 = max(0, int(y + h * 0.2))
        y2 = min(h_img, int(y + h * 0.6))

        if x2 <= x1 or y2 <= y1:
            return None

        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def _try_reidentify(self, centroid, hist):
        """
        Checks short-term memory using Position + Time + Color.
        Returns the old object_id if a good match is found, otherwise None.
        """
        if hist is None or not self.memory:
            return None

        best_id = None
        best_score = -1.0

        for mem_id, data in list(self.memory.items()):
            dist = math.dist(centroid, data["centroid"])
            if dist > self.reid_distance:
                continue

            if data["hist"] is None:
                continue

            score = cv2.compareHist(hist, data["hist"], cv2.HISTCMP_CORREL)
            if score >= self.color_threshold and score > best_score:
                best_score = score
                best_id = mem_id

        if best_id is not None:
            # Remove from memory so it can't be reused twice
            del self.memory[best_id]

        return best_id

    def _age_memory(self):
        """Ages stored memories and removes ones that are too old."""
        for mem_id in list(self.memory.keys()):
            self.memory[mem_id]["age"] += 1
            if self.memory[mem_id]["age"] > self.memory_frames:
                del self.memory[mem_id]

    def register(self, centroid, hist=None):
        reused_id = self._try_reidentify(centroid, hist)

        if reused_id is not None:
            self.objects[reused_id] = centroid
            self.disappeared[reused_id] = 0
            self.histograms[reused_id] = hist
        else:
            self.objects[self.next_object_id] = centroid
            self.disappeared[self.next_object_id] = 0
            self.histograms[self.next_object_id] = hist
            self.next_object_id += 1

    def deregister(self, object_id):
        # Move to short-term memory instead of forgetting immediately
        self.memory[object_id] = {
            "centroid": self.objects[object_id],
            "hist": self.histograms.get(object_id),
            "age": 0,
        }
        del self.objects[object_id]
        del self.disappeared[object_id]
        self.histograms.pop(object_id, None)

    def update(self, boxes, frame=None):
        self._age_memory()

        centroids = []
        hists = []

        for box in boxes:
            x, y, w, h = box
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            centroids.append((cx, cy))
            hists.append(self._compute_color_hist(frame, box))

        # No detections in this frame
        if len(centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        # No active objects yet
        if not self.objects:
            for centroid, hist in zip(centroids, hists):
                self.register(centroid, hist)
            return self.objects

        # Match new centroids with existing active objects
        unmatched = set(range(len(centroids)))

        for object_id in list(self.objects.keys()):
            old_centroid = self.objects[object_id]
            best_index = None
            best_distance = float("inf")

            for i in unmatched:
                distance = math.dist(old_centroid, centroids[i])
                if distance < best_distance:
                    best_distance = distance
                    best_index = i

            if best_index is not None and best_distance <= self.max_distance:
                self.objects[object_id] = centroids[best_index]
                self.disappeared[object_id] = 0
                if hists[best_index] is not None:
                    self.histograms[object_id] = hists[best_index]
                unmatched.remove(best_index)
            else:
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

        # Register unmatched detections (will check short-term memory first)
        for i in unmatched:
            self.register(centroids[i], hists[i])

        return self.objects
