"""数据集注册：同一网络可使用任意预定义的视图类型和数量。"""
from datasets.cub import build_cub_datasets, load_cub
from datasets.mat_dataset import build_mat_datasets, read_mat


DATASETS = {
    "CUB": (build_cub_datasets, load_cub),
    "CALTECH101-20": (build_mat_datasets, read_mat),
    "CALTECH101-ALL": (build_mat_datasets, read_mat),
    "OUT-SCENE": (build_mat_datasets, read_mat),
    "NUS-WIDE": (build_mat_datasets, read_mat),
    "REUTERS": (build_mat_datasets, read_mat),
    "CCV": (build_mat_datasets, read_mat),
    "COIL20": (build_mat_datasets, read_mat),
}


def get_dataset(name):
    # 未注册名称同样支持通用 MAT；具体布局必须由真实文件验证
    return DATASETS.get(name.upper(), (build_mat_datasets, read_mat))
