# Simplified common utilities for inference only
import numpy as np
import importlib
import torch


def get_model(cfg):
    """Load model based on dataset configuration"""
    return importlib.import_module('model.model_' + cfg.dataset.lower()).get_model(cfg)


def initialize_weights(*models):
    """Initialize weights for models"""
    for model in models:
        real_init_weights(model)


def real_init_weights(m):
    """Recursively initialize weights"""
    if isinstance(m, list):
        for mini_m in m:
            real_init_weights(mini_m)
    else:
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.Linear):
            m.weight.data.normal_(0.0, std=0.01)
        elif isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.constant_(m.weight, 1)
            torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.Module):
            for mini_m in m.children():
                real_init_weights(mini_m)
