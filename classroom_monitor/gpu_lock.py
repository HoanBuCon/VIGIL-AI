"""One process-wide lock around GPU work of the Classroom pipeline.

Several Live rooms run in one Hub process, each on its own thread, and share one GPU (the SixDRepNet
head-pose model is even one shared instance). Loading a model onto the GPU in one room while another
room runs inference, or converting the shared model to half precision while it is in use, crashed both
rooms with ``CUDA error: misaligned address``. The GPU runs one kernel stream at a time anyway, so
serialising model loads and forward passes costs little throughput and removes the race.

Re-entrant so a locked section may call another locked helper.
"""

from __future__ import annotations

import threading

GPU_LOCK = threading.RLock()
