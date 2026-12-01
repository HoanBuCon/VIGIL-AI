"""Behaviour model of VIGIL Classroom: what a student's upper body does over a few seconds.

No exam footage with behaviour labels exists, so the model is trained on NTU RGB+D 120
3D skeletons re-projected to the overhead view of an exam-room camera, and checked on
the real demo rooms (people who are mostly just writing, and the proctors' decisions).

Every source is turned into the same sequence (``skeleton.py``):

* 9 upper-body joints (``JOINTS``): legs are hidden by the desks in an exam room;
* ``float32 [T, 9, 3]``: x, y in pixels of the source image and a confidence (0 = missing);
* 10 frames per second (``FPS``), windows of ``WINDOW`` frames (3 s).
"""
