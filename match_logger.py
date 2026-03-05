import csv
import os
from datetime import datetime

class MatchLogger:
    def __init__(self, path="match_scores.csv"):
        self.path = path
        self._ensure_header()

    def _ensure_header(self):
        if os.path.exists(self.path):
            return
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "ts",
                "probe_user_id",
                "gallery_user_id",
                "is_genuine",
                "best_hd",
                "best_shift",
                "valid_bits",
                "probe_template_id",
                "gallery_template_id",
            ])

    def log(self, probe_user_id, gallery_user_id, is_genuine,
            best_hd, best_shift, valid_bits,
            probe_template_id=None, gallery_template_id=None):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                datetime.utcnow().isoformat(),
                probe_user_id,
                gallery_user_id,
                int(is_genuine),
                float(best_hd),
                int(best_shift),
                int(valid_bits),
                probe_template_id,
                gallery_template_id,
            ])