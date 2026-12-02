class LineCounter:
    """Counts people crossing two horizontal lines.
    IN  = crossing the upper line going down.
    OUT = crossing the lower line going up.
    """

    def __init__(self, upper_y, lower_y):
        self.upper_y = upper_y
        self.lower_y = lower_y

        self.prev_y = {}
        self.counted_in = set()
        self.counted_out = set()

        self.in_count = 0
        self.out_count = 0

    def update(self, track_id, cy):
        if track_id not in self.prev_y:
            self.prev_y[track_id] = cy
            return

        prev = self.prev_y[track_id]

        # IN
        if prev < self.upper_y <= cy and track_id not in self.counted_in:
            self.in_count += 1
            self.counted_in.add(track_id)
            print(f"IN  -> ID {track_id}  (total IN: {self.in_count})")

        # OUT
        if prev > self.lower_y >= cy and track_id not in self.counted_out:
            self.out_count += 1
            self.counted_out.add(track_id)
            print(f"OUT -> ID {track_id}  (total OUT: {self.out_count})")

        self.prev_y[track_id] = cy