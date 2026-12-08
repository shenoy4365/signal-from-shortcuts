"""Deterministic ANTs helpers.

fix_seed(ants): ANTsPy passes a random seed to antsRegistration only through ants.config._random_seed (a
random_seed= keyword argument to ants.registration() is silently ignored). With a seed and one ITK thread
(ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1, set before ants is imported), rigid/affine registrations with random
metric sampling are bit-identical across runs.

atropos(): deterministic Atropos call (used by 02a_n4_tissue.py and 14_proteas.py).

ants.atropos() seeds Atropos's k-means initialisation from the clock, and for multi-image input it drops extra
options, so the fixed-seed switch (Atropos -r 0, "--use-random-seed 0") cannot be passed to it. This function makes
the same call as ants.atropos() (antspyx 0.6.3) with -r 0 added, so repeated runs give identical labels.
"""
import glob
import os
from tempfile import mkdtemp

import ants
from ants.internal import get_lib_fn, get_pointer_string, process_arguments


def atropos(a, x, i="kmeans[3]", m="[0.2,1x1x1]", c="[5,0]"):
    a = list(a) if isinstance(a, (list, tuple)) else [a]
    tdir = mkdtemp(prefix="atropos_")
    probs = os.path.join(tdir, "prob%02d.nii.gz")
    outimg = a[0].clone("unsigned int")
    args = {"d": outimg.dimension, "m-MULTINAME-0": m, "o": f"[{get_pointer_string(outimg)},{probs}]", "c": c,
            "m-MULTINAME-1": m, "i": i, "x": x.clone("unsigned int"), "r": 0}
    for k, img in enumerate(a):
        args[f"a-MULTINAME-{k}"] = img
    if get_lib_fn("Atropos")(process_arguments(args)) != 0:
        raise RuntimeError("Atropos failed")
    for f in glob.glob(os.path.join(tdir, "*")):
        os.remove(f)
    os.rmdir(tdir)
    return {"segmentation": outimg.clone("float")}


SEED = 1


def fix_seed(ants):
    ants.config._random_seed = SEED
