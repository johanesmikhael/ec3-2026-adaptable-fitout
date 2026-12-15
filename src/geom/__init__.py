import numpy as np
np.seterrcall(None)           # no write−method required
np.seterr(all='ignore')       # never trigger the callback

np.set_printoptions(formatter={'float': '{:.5f}'.format})