import torch
import os
import typing

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    """
    Dump all the states from the first three parameters into the file-like object out.
    """
    model_state_dict = model.state_dict()
    optimizer_state_dict = optimizer.state_dict()
    checkpoint = {
        'model': model_state_dict,
        'optimizer': optimizer_state_dict,
        'iteration': iteration
    }
    torch.save(checkpoint, out)

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    Load a checkpoint from src, and then recover the model and optimizer states from that checkpoint.
    :param src: path or file-like object
    :param model: new model to load checkpoint into
    :param optimizer: new optimizer to load checkpoint into
    :return: iteration: the iteration number that was saved to the checkpoint
    """
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    iteration = checkpoint['iteration']
    return iteration


