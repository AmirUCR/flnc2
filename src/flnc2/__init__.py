import os

# Hide TensorFlow's C++ INFO/WARNING startup lines (oneDNN, CPU instruction
# notices). Must be set before TensorFlow is first imported, so it lives here.
# Errors still show. Set TF_CPP_MIN_LOG_LEVEL=0 yourself to see everything.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

__version__ = "0.1.4"
