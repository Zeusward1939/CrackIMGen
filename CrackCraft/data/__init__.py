import importlib
import torch.utils.data
from collections import Counter
from data.base_dataset import BaseDataset


def find_dataset_using_name(dataset_name):


    dataset_filename = "data." + dataset_name + "_dataset"
    datasetlib = importlib.import_module(dataset_filename)


    dataset = None
    target_dataset_name = dataset_name.replace('_', '') + 'dataset'
    for name, cls in datasetlib.__dict__.items():
        if name.lower() == target_dataset_name.lower() \
           and issubclass(cls, BaseDataset):
            dataset = cls

    if dataset is None:
        raise ValueError("In %s.py, there should be a subclass of BaseDataset "
                         "with class name that matches %s in lowercase." %
                         (dataset_filename, target_dataset_name))

    return dataset


def get_option_setter(dataset_name):
    dataset_class = find_dataset_using_name(dataset_name)
    return dataset_class.modify_commandline_options


def create_dataloader(opt):
    dataset = find_dataset_using_name(opt.dataset_mode)
    instance = dataset()
    instance.initialize(opt)
    print("dataset [%s] of size %d was created" %
          (type(instance).__name__, len(instance)))
    sampler = None
    shuffle = not opt.serial_batches
    if opt.isTrain and getattr(opt, 'mat_balance', False) and not opt.serial_batches:
        counts = Counter(instance.material_names)
        weights = [1.0 / counts[name] for name in instance.material_names]
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, num_samples=len(instance), replacement=True)
        shuffle = False
        print('material sampling: balanced (%s)' % ', '.join(
            '%s=%d' % item for item in sorted(counts.items())))

    num_workers = max(0, int(opt.nThreads))
    loader_options = {
        'batch_size': opt.batchSize,
        'shuffle': shuffle,
        'sampler': sampler,
        'num_workers': num_workers,
        'drop_last': opt.isTrain,
        'pin_memory': bool(getattr(opt, 'pin_memory', True) and len(opt.gpu_ids) > 0),
    }
    if num_workers > 0:
        loader_options['persistent_workers'] = bool(
            getattr(opt, 'persistent_workers', True))
        loader_options['prefetch_factor'] = max(
            1, int(getattr(opt, 'prefetch_factor', 2)))
    dataloader = torch.utils.data.DataLoader(instance, **loader_options)
    return dataloader
