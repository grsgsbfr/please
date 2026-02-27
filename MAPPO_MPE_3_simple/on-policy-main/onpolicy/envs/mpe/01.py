import numpy as np

a = [0,1,2]
b = [1,2,3]
print(np.concatenate([a]+[b]))
print(np.concatenate([a]*3))