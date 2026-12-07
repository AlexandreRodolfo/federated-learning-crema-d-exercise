import numpy as np
import os

SENTENCES = ['DFA', 'IEO', 'IOM', 'ITH', 'ITS', 'IWL', 'IWW', 'MTI', 'TAI', 'TIE', 'TSI', 'WSI']
float_arr_prep = lambda arr : np.array(arr, dtype=np.float32)
sent_arr_prep = lambda arr : np.array([np.eye(12)[SENTENCES.index(a)] for a in arr], dtype=bool)

CREMA_D_FEATURES = {}
for npy in os.listdir("features"):
    if not npy.endswith(".npy"): continue
    npy_name = npy.split(".")[0]
    CREMA_D_FEATURES[npy_name] = (sent_arr_prep if npy.startswith("sentence") else float_arr_prep)(np.load(os.path.join("features", npy)))
CREMA_D_FEATURES["id"] = np.load("id.npy").reshape(-1,1)
CREMA_D_FEATURES["y"] = np.load("y.npy")