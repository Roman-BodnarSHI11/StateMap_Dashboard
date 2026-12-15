"""Вибір пристрою для навчання нейромереж (параметричний UMAP, автокодувальник): GPU NVIDIA (CUDA), CPU або
Apple MPS. Пристрій задає змінна середовища STATEMAP_DEVICE або параметр DEVICE (statemap/config.py):

    auto  – CUDA, якщо доступна й підтримує відеокарту, інакше CPU (типово);
    cuda  – лише GPU NVIDIA (можна вказати номер: cuda:0); помилка, якщо CUDA недоступна;
    cpu   – лише CPU;
    mps   – GPU Apple Silicon (лише за явного вибору).

Для RTX 50xx (архітектура Blackwell, sm_120) потрібен PyTorch ≥ 2.7, зібраний з CUDA ≥ 12.8
(див. requirements-cuda.txt і README, розділ «Навчання на GPU (Windows)»)."""
import sys

import torch

_INSTALL_HINT = ("Встановіть збірку PyTorch з CUDA 12.8: pip install -r requirements-cuda.txt "
                 "(див. README, «Навчання на GPU (Windows)»).")


def _cuda_problem(dev):
    """Причина, з якої CUDA не можна використати на пристрої dev, або None."""
    if torch.version.cuda is None:
        return f"встановлено збірку PyTorch {torch.__version__} без CUDA (лише CPU). {_INSTALL_HINT}"
    if not torch.cuda.is_available():
        return ("CUDA недоступна: немає GPU NVIDIA або драйвер застарий "
                f"(PyTorch {torch.__version__}, CUDA {torch.version.cuda}).")
    index = dev.index or 0
    if index >= torch.cuda.device_count():
        return f"немає GPU з номером {index} (доступно {torch.cuda.device_count()})."
    major, minor = torch.cuda.get_device_capability(index)
    arch = f"{major}{minor}"
    if not any(a.endswith(f"_{arch}") for a in torch.cuda.get_arch_list()):
        return (f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) не підтримує "
                f"{torch.cuda.get_device_name(index)} (sm_{arch}). {_INSTALL_HINT}")
    return None


def _setup_cuda():
    # TF32 на тензорних ядрах RTX: множення матриць float32 у кілька разів швидше за незначної втрати точності.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def get_device(name="auto"):
    """Пристрій навчання за назвою: "auto" | "cuda" | "cuda:N" | "cpu" | "mps" (або torch.device)."""
    if isinstance(name, torch.device):
        name = str(name)
    name = (name or "auto").strip().lower()
    if name == "auto":
        problem = _cuda_problem(torch.device("cuda"))
        if problem is None:
            _setup_cuda()
            return torch.device("cuda", 0)
        if torch.cuda.is_available() or sys.platform != "darwin":   # на macOS CUDA не буває – без повідомлення
            print(f"Навчання на CPU: {problem}")
        return torch.device("cpu")
    dev = torch.device(name)
    if dev.type == "cuda":
        problem = _cuda_problem(dev)
        if problem is not None:
            raise RuntimeError(f"Пристрій {name}: {problem}")
        _setup_cuda()
        return torch.device("cuda", dev.index or 0)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Пристрій mps: Apple MPS недоступний на цій машині.")
    if dev.type not in ("cpu", "mps"):
        raise ValueError(f"Невідомий пристрій {name!r}: очікується auto, cuda, cpu або mps.")
    return dev


def describe(dev):
    """Опис пристрою для журналу й info.json."""
    dev = torch.device(dev)
    if dev.type == "cuda":
        index = dev.index or 0
        props = torch.cuda.get_device_properties(index)
        return (f"GPU {props.name} (cuda:{index}, {props.total_memory / 2 ** 30:.0f} ГБ, "
                f"sm_{props.major}{props.minor}) · PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    if dev.type == "mps":
        return f"GPU Apple MPS · PyTorch {torch.__version__}"
    return f"CPU ({torch.get_num_threads()} потоків) · PyTorch {torch.__version__}"


def sync(dev):
    """Очікування завершення обчислень на GPU – для коректного вимірювання часу навчання."""
    dev = torch.device(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()
