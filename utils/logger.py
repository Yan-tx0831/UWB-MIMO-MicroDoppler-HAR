import os
import logging
import sys
from datetime import datetime


def get_logger(save_dir, exp_name):
    """
    Creates a logger that outputs to both a file and the console.

    Args:
        save_dir (str): Directory to save the log file.
        exp_name (str): Name of the experiment, used for the log filename.

    Returns:
        logging.Logger: Configured logger object.
    """
    # Ensure the directory exists
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Define log file path
    log_file = os.path.join(save_dir, f"{exp_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logger = logging.getLogger(exp_name)
    logger.setLevel(logging.INFO)

    # [CRITICAL] Prevent duplicate handlers if the function is called multiple times
    if logger.hasHandlers():
        logger.handlers.clear()

    # 1. File Handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)

    # 2. Console (Stream) Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)

    # Define format
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    # Add handlers
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger
