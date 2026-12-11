#!/bin/bash
exec sbatch --partition=gpu --gres=gpu:1 "$@"
