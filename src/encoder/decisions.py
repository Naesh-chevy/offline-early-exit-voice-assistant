"""Decision constants shared by training (exits.py) and the on device runtime.

Kept free of torch so the runtime (policy, segmented tflite encoder, pipeline, bench_exits) runs on the Pi
without torch installed, and torch's ~250 MB does not end up in the measured memory.
"""
ACT, CONTINUE, REJECT = 0, 1, 2
NO_OPTION = -1e4   # logit for an option that is not allowed, softmax makes it ~0
