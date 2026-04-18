import torch

def dice_loss(pred, target):
    smooth = 1e-5
    intersection = (pred * target).sum()
    return 1 - (2*intersection + smooth) / (pred.sum() + target.sum() + smooth)


def dice_score(pred, target):
    pred = (pred > 0.5).float()   # convert probabilities to 0/1
    intersection = (pred * target).sum()
    return (2 * intersection) / (pred.sum() + target.sum() + 1e-5)