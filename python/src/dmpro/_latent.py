"""Latent grid identity checks shared by encoding and NMF."""

GRID_KEYS = ("probe_ids", "bin_starts", "latent_width")


def validate_grid_metadata(frame, expected=None, required=False):
    present = {key for key in GRID_KEYS if key in frame.attrs}
    if not present and not required:
        return
    if present != set(GRID_KEYS):
        raise ValueError("Missing latent grid metadata; explicitly bind the original grid")
    if expected is not None:
        for key in GRID_KEYS:
            actual, wanted = frame.attrs[key], expected[key]
            if key != "latent_width":
                actual, wanted = tuple(actual), tuple(wanted)
            if actual != wanted:
                raise ValueError("Latent grid metadata does not match the expected grid")
