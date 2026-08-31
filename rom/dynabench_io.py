import numpy as np
from dynabench.dataset import DynabenchIterator
from omegaconf import DictConfig

def get_dynabench_iterator(data_cfg: DictConfig) -> DynabenchIterator:
    """
    Initialize the iterator for a dataset.
    
    Parameters:
    - data_cfg (DictConfig) – Configuration parameters for the data loader.
    """
    return DynabenchIterator(
        split=data_cfg.split,
        equation=data_cfg.equation,
        structure=data_cfg.structure,
        resolution=data_cfg.resolution,
        base_path=data_cfg.base_path, 
        lookback=data_cfg.lookback,
        rollout=data_cfg.rollout,
        download=data_cfg.download
    )

def load_simulation_sample(iterator: DynabenchIterator, n: int) -> np.ndarray:
    """
    Load a specific simulation sample from the iterator and return it as a numpy array.
    
    Parameters:
    - iterator (DynabenchIterator): The dataset iterator.
    - n (int): The index of the sample to load.
    """
    sample = iterator[n]
    return np.asarray(sample.x)