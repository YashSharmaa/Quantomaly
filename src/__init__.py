"""
Quantomaly: Partitioned Quantum Neural Network for Smart Grid Anomaly Detection

A quantum machine learning framework for detecting anomalies in smart grid systems
with certified adversarial robustness via quantum noise privacy amplification.

Author: Yash Sharma
Email: connect@yashsharma.ai
Website: yashsharma.ai
"""

from src.models.qupid import QUPID
from src.models.r_qupid import RQUPID
from src.data.phasor import PhasorData
from src.training.trainer import QUPIDTrainer

__version__ = "0.1.0"
__author__ = "Yash Sharma"
__email__ = "connect@yashsharma.ai"

__all__ = [
    "QUPID",
    "RQUPID",
    "PhasorData",
    "QUPIDTrainer",
]
