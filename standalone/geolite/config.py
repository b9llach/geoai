"""Constants shared across the standalone package (mirrors geoai.config)."""

CROP_SIZE = 384
CROP_FOV_DEG = 90
CROP_HEADINGS_DEG: tuple[int, ...] = (0, 90, 180, 270)

SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

DEFAULT_BACKBONE = "google/siglip2-so400m-patch14-384"
