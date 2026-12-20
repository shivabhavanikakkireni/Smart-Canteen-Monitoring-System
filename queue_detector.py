import cv2
import numpy as np


class QueueDetector:
    def __init__(self, polygon_points):
        """
        polygon_points: list of (x, y) tuples defining the queue boundary.
        We convert it to a NumPy array of shape (N, 1, 2) with int32 type,
        which is the exact format OpenCV requires for polygon functions.
        """
        self.polygon = np.array(polygon_points, dtype=np.int32).reshape((-1, 1, 2))

    def is_inside_queue(self, centroid):
        """
        Returns True if the (cx, cy) centroid is inside or on the edge of the polygon.
        """
        cx, cy = centroid
        # Convert to float tuple for OpenCV compatibility
        result = cv2.pointPolygonTest(self.polygon, (float(cx), float(cy)), False)
        return result >= 0

    def get_people_in_queue(self, objects):
        """
        objects: dict of {object_id: (cx, cy)} from the tracker.
        Returns a list of object_ids currently inside the queue polygon.
        """
        people_in_queue = []
        for object_id, centroid in objects.items():
            if self.is_inside_queue(centroid):
                people_in_queue.append(object_id)
        return people_in_queue

    def draw_queue_region(self, frame, color=(255, 0, 0), thickness=3):
        """
        Draws the closed polygon boundary onto the video frame.
        """
        cv2.polylines(frame, [self.polygon], isClosed=True, color=color, thickness=thickness)
        return frame
