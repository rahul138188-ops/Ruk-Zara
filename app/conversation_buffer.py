from collections import deque


class Conversation:
    def __init__(self):
        self.rows = deque(maxlen=64)
        self.seen = 0
        self.anchor = None
        self.previous_emotion = None
        self.alerted = False
        self.last = None

    def append(self, rows):
        for row in rows:
            self.rows.append(dict(row, id=self.seen))
            self.seen += 1

    def context(self):
        rows = list(self.rows)
        if self.anchor and all(r["id"] != self.anchor["id"] for r in rows):
            rows.insert(0,self.anchor)
        return rows

    def warning(self, score, threshold):
        elevated = score is not None and score >= threshold
        alert = elevated and not self.alerted
        if score is not None:
            self.alerted = elevated
        return alert

