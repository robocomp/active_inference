"""stock: overlay — the front camera's picture with the box the robot believes an object occupies drawn on it in
perspective (args: the object's name, e.g. refrigerator_26, or its class for the nearest one)."""
import sys

from rcanvas import draw_outline_on_image, save_image

name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None
if name is None:
    raise SystemExit("overlay needs an object: its name (refrigerator_26) or its class (refrigerator)")
try:
    save_image(draw_outline_on_image(name))
except ValueError as e:
    raise SystemExit(str(e))
