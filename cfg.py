from yacs.config import CfgNode as CN


def get_cfg():
    return _C.clone()


# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------
_C = CN()


_C.VERSION = 1
_C.MODEL = CN()
_C.MODEL.DEVICE = "cuda"
_C.MODEL.WEIGHTS = ""

# -----------------------------------------------------------------------------
# Custom CLIP options
# -----------------------------------------------------------------------------
_C.MODEL.CLIP_NAME = "RN50"
_C.MODEL.TEXT_PREFIX = '"'
_C.MODEL.TEXT_SUFFIX = '"'
_C.MODEL.USE_ITM = True
_C.MODEL.ITM_WEIGHT = 1.0

# -----------------------------------------------------------------------------
# Position adapter options
# -----------------------------------------------------------------------------
_C.MODEL.VIS_POS_ADAPTER = CN({"ENABLED": False})
_C.MODEL.VIS_POS_ADAPTER.REDUCTION = 64

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
_C.INPUT.IMAGE_SIZE = 512
_C.INPUT.RESIZE_MODE = "longside"   # "longside", "shortside"
_C.INPUT.PAD_DIVISOR = 32

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
_C.DATASETS.TRAIN = ""
_C.DATASETS.TEST = ""

# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
_C.DATALOADER.NUM_WORKERS = 16

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_C.SOLVER = CN()
_C.SOLVER.IMS_PER_BATCH = 64
_C.SOLVER.MAX_EPOCH = 10
_C.SOLVER.BASE_LR = 0.0005
_C.SOLVER.WEIGHT_DECAY = 0.01
_C.SOLVER.LR_SCHEDULER_NAME = "const"
_C.SOLVER.WARMUP_ITERS = 0  # since clip model are well pretrained
_C.SOLVER.CHECKPOINT_PERIOD = 1
_C.SOLVER.CLIP_GRADIENTS = CN({"ENABLED": False})
_C.SOLVER.CLIP_GRADIENTS.CLIP_TYPE = "value"
_C.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 1.0
_C.SOLVER.CLIP_GRADIENTS.NORM_TYPE = 2.0

# ---------------------------------------------------------------------------- #
# Specific train/test options
# ---------------------------------------------------------------------------- #
_C.TRAIN = CN()
_C.TRAIN.LOG_PERIOD = 10
_C.TEST = CN()
_C.TEST.K_TEST = 32

# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
_C.DATA_ROOT = "./data"
_C.OUTPUT_DIR = "./output"
_C.CUDNN_BENCHMARK = False
