# results

Only the latest run is kept here: the factory-room G2 pick-and-lift example in
[`factory_room/`](factory_room/).

The older simple-scene run, full-resolution three/four-view videos and
individual camera streams were removed to keep the repository small.  They can
be regenerated with the default task:

```bash
.venv/bin/python tasks/pick_lift.py
# or, for the factory room:
.venv/bin/python tasks/pick_lift.py \
  --scene model/scene_pick_factory.xml --out-dir results/factory_room
```
