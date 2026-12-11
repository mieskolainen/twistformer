# Floating-point protection constants for IEEE-754 float64 geometry kernels
#
# mikael.mieskolainen@cern.ch (2026)

import sys

# Unified zero-division, norm, variance and log-argument floor (~4.5e3 * float64 eps)
EPS = 1.0e-12

# Smallest positive normal float64 for internal underflow protection
TINY = sys.float_info.min
