# Command-line entry point for label-free checkpoint prediction
#
# mikael.mieskolainen@cern.ch (2026)

from .evaluate import predict

if __name__ == "__main__":
    predict()
