"""PhysHow: physical manipulation environments for a mobile Franka arm, judged in simulation."""

import os

for _threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_threads, "1")


def make(task_id, *, interface="joint", **kwargs):
    """Create a PhysHow-Studio environment for policy evaluation."""
    from physhow.eval.policy import make as create
    return create(task_id, interface=interface, **kwargs)
