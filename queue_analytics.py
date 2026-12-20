
import time


class QueueAnalytics:

    def __init__(self):
        self.queue_counts = []
        self.person_entry_times = {}
        self.person_dwell_times = {}

    def update(self, queue_people, timestamp=None):

        if timestamp is None:
            timestamp = time.time()

        # Current queue count
        current_count = len(queue_people)

        self.queue_counts.append(current_count)

        # Record entry time for new people
        for person_id in queue_people:

            if person_id not in self.person_entry_times:
                self.person_entry_times[person_id] = timestamp

        # Calculate dwell time for people currently in queue
        for person_id in queue_people:

            entry_time = self.person_entry_times[person_id]

            self.person_dwell_times[person_id] = (
                timestamp - entry_time
            )

        # Remove people who have left the queue
        people_inside = set(queue_people)

        for person_id in list(self.person_entry_times):

            if person_id not in people_inside:

                entry_time = self.person_entry_times.pop(person_id)

                self.person_dwell_times[person_id] = (
                    timestamp - entry_time
                )

    def get_summary(self):

        current_count = (
            self.queue_counts[-1]
            if self.queue_counts else 0
        )

        peak_count = (
            max(self.queue_counts)
            if self.queue_counts else 0
        )

        average_count = (
            sum(self.queue_counts) / len(self.queue_counts)
            if self.queue_counts else 0
        )

        return {
            "current_queue": current_count,
            "peak_queue": peak_count,
            "average_queue": round(average_count, 2),
            "person_dwell_times": self.person_dwell_times.copy()
        }
