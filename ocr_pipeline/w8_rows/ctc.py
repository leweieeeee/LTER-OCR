import math

import numpy as np

from .. import models

def decode_positions(scores, characters, width, padded_width, valid_width, left=0):
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[-1] != len(characters):
        raise ValueError("CTC output and character dictionary do not match")
    allowed = [i for i, char in enumerate(characters) if i == 0 or
               (isinstance(char, str) and char and all(32 <= ord(c) <= 126 for c in char))]
    chosen = np.asarray(allowed)[scores[:, allowed].argmax(axis=-1)]
    probs = scores[np.arange(len(scores)), chosen]
    steps = len(chosen)
    if min(width, padded_width, valid_width, steps) <= 0 or valid_width > padded_width:
        raise ValueError("Invalid CTC image dimensions")
    valid_steps = steps * valid_width / padded_width
    output = []
    start = 0
    for end in range(1, steps + 1):
        if end < steps and chosen[end] == chosen[start]:
            continue
        if chosen[start] != 0 and start < valid_steps:
            a = max(0.0, min(valid_steps, float(start)))
            b = max(a, min(valid_steps, float(end)))
            x1, x2 = left + width * a / valid_steps, left + width * b / valid_steps
            output.append({"char": characters[chosen[start]], "x1": x1, "x2": x2,
                           "x": (x1 + x2) / 2, "confidence": float(probs[start:end].max()),
                           "time_start": start, "time_end": end})
        start = end
    return output


class RowRecognizer:
    def __init__(self, config):
        wrapper = models.recognition_model(config)
        self.predictor = wrapper.paddlex_predictor
        decoder = self.predictor.post_op
        self.decoder = getattr(decoder, "_inner", decoder)
        self.characters = self.decoder.character

    def predict(self, rows, batch_size=4):
        results = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images = [r["image"] for r in batch]
            raw = self.predictor.pre_tfs["Read"](images)
            resized = self.predictor.pre_tfs["ReisizeNorm"](raw)
            tensor = self.predictor.pre_tfs["ToBatch"](resized)
            predictions = self.predictor.runner(x=tensor)
            scores = np.asarray(predictions[0])
            if scores.ndim != 3 or scores.shape[0] != len(batch):
                raise ValueError(f"Unexpected CTC output shape {scores.shape}")
            padded_width = tensor[0].shape[-1]
            for i, (row, score) in enumerate(zip(batch, scores)):
                h, w = row["image"].shape[:2]
                height = resized[i].shape[1]
                valid_width = min(resized[i].shape[-1], 3200, math.ceil(height * w / h))
                chars = decode_positions(score, self.characters, w, padded_width, valid_width, row["x1"])
                results.append({"row": row["row"], "panel": row["panel"], "chars": chars,
                                "text": "".join(c["char"] for c in chars), "valid_width": valid_width,
                                "padded_width": padded_width, "time_steps": len(score)})
        return results

